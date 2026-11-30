"""Offline evaluation contracts. Last modified: 2026-12-01."""

import asyncio
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image, ImageOps

from juice.model.inference import CheckpointPolicy
from juice.utils.mosaic import MOSAIC_CAMERAS, SINGLE_TOP, T_MOSAIC, t_mosaic
from evaluation.simulation.core.metrics import summarize_episodes
from deployment.model_server.protocol import dispatch, pack_message, unpack_message
from evaluation.simulation.benchmarks.robotwin2.adapter import ModelClient, eval as robotwin_eval, reset_model
from evaluation.simulation.benchmarks.robotwin2.environment import can_defer_observations, policy_camera_args
from tests.helpers.vla import model


class FakeText(torch.nn.Module):
    tokenizer = SimpleNamespace(unk_token_id=99)

    def tokenize(self, texts):
        from juice.model.representations import TextBatch

        ids = torch.tensor([[2, 1, 0, 0, 0, 0]] * len(texts))
        return TextBatch.from_ids(ids, ids.ne(0))

    def encode(self, text_batch, dtype):
        return torch.zeros(len(text_batch.ids), 6, 8, dtype=dtype)

    def decode(self, ids):
        return "yes" if ids == [2] else ""


class FakeImage(torch.nn.Module):
    def forward(self, pixels):
        return torch.zeros(len(pixels), 4, 8, device=pixels.device)


def make_policy():
    cfg = SimpleNamespace(action_horizon=5, text_canvas=6, image_size=224, image_space="siglip2",
                          noise_scale=1., text_noise_scale=2., action_noise_scale=1.,
                          qa_answer_window=3)
    norm = {"mode": "hwm_affine", "scale": [2., 3., 4.], "shift": [1., 2., 3.],
            "fields": ["joint_1", "joint_2", "gripper"],
            "semantics": "absolute_observed_joint_target", "provenance": {"test": "v1"}}
    image_encoder = FakeImage()
    network = model()
    network.cfg.action_normalization = "hwm_affine"
    return CheckpointPolicy(network, cfg, {"test": norm}, image_encoder, FakeText(), steps=2)


class PolicyTest(unittest.TestCase):
    def test_checkpoint_policy_does_not_require_lmdb(self):
        result = subprocess.run(
            [sys.executable, "-B", "-c",
             "import sys; sys.modules['lmdb'] = None; "
             "from juice.model.inference import CheckpointPolicy; "
             "assert 'juice.dataloader.trajectory.catalog' not in sys.modules; "
             "assert 'juice.dataloader.trajectory.tasks' not in sys.modules"],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_checkpoint_loading_is_strict_and_does_not_load_optimizer(self):
        policy = make_policy()
        payload = {"architecture": policy.model.cfg.to_dict(), "config": vars(policy.config),
                   "ema": policy.model.state_dict(), "trajectory_normalization": policy.normalizations,
                   "objective_names": list(__import__("juice.training.objectives.vla", fromlist=["TASKS"]).TASKS)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            torch.save(payload, path)
            with mock.patch("juice.model.inference.build_image_encoder", return_value=policy.image_encoder), \
                    mock.patch("juice.model.inference.T5TextEncoder", return_value=policy.text_encoder):
                loaded = CheckpointPolicy.from_checkpoint(path, device="cpu", steps=2)
                self.assertEqual(loaded.metadata["weight_variant"], "ema")
                self.assertEqual((loaded.camera_layout, loaded.cameras), (SINGLE_TOP, ("top",)))
                self.assertEqual(loaded.metadata["camera_roles"], ["main"])
                self.assertEqual(loaded.metadata["action_prediction_target"], "x")
                torch.save({**payload, "config": {**payload["config"], "camera_layout": T_MOSAIC,
                                                  "cameras": list(MOSAIC_CAMERAS),
                                                  "action_prediction_target": "v"}}, path)
                loaded = CheckpointPolicy.from_checkpoint(path, device="cpu", steps=2)
                self.assertEqual((loaded.camera_layout, loaded.cameras), (T_MOSAIC, MOSAIC_CAMERAS))
                self.assertEqual(loaded.metadata["image_count"], 3)
                self.assertEqual(loaded.metadata["action_prediction_target"], "v")
                cameras = {name: np.zeros((20, 20, 3), dtype=np.uint8) for name in MOSAIC_CAMERAS}
                with mock.patch("juice.model.inference.sample_vla",
                                return_value={"A": torch.zeros(1, 5, 3)}) as sampler:
                    loaded.predict_action([{"images_by_camera": cameras, "lang": "pick cup"}])
                self.assertEqual(sampler.call_args.kwargs["action_prediction_target"], "v")
                broken = dict(payload, objective_names=list(reversed(payload["objective_names"])))
                torch.save(broken, path)
                with self.assertRaisesRegex(ValueError, "objective"):
                    CheckpointPolicy.from_checkpoint(path, device="cpu")

    def test_robotwin_named_observation_is_assembled_lazily_and_served_as_one_image(self):
        original = make_policy()
        cfg = SimpleNamespace(**vars(original.config), camera_layout=T_MOSAIC, cameras=MOSAIC_CAMERAS)
        policy = CheckpointPolicy(original.model, cfg, original.normalizations, original.image_encoder,
                                  original.text_encoder, steps=2)
        frames = {"top": np.full((30, 40, 3), 65, np.uint8),
                  "left_wrist": np.full((30, 40, 3), 123, np.uint8),
                  "right_wrist": np.full((30, 40, 3), 194, np.uint8)}
        capture = mock.Mock(return_value=torch.zeros(1, 4, 8))
        policy.image_encoder = capture
        requests = []

        class Connection:
            metadata = {**policy.metadata, "available_unnorm_keys": ["robotwin2_fixture"],
                        "default_unnorm_key": "robotwin2_fixture", "action_contracts": {},
                        "action_format": "holobrain_joint_qpos", "action_native_dim": 14}

            def predict_action(self, request):
                request = unpack_message(pack_message(request))
                requests.append(request)
                response = dispatch(policy, {"examples": request["examples"]})
                if response["ok"]:
                    response["data"]["actions"] = np.zeros((1, 5, 14))
                return response

        client = ModelClient(connection=Connection())
        observation = mock.Mock(return_value={
            "observation": {"head_camera": {"rgb": frames["top"]},
                            "left_camera": {"rgb": frames["left_wrist"]},
                            "right_camera": {"rgb": frames["right_wrist"]}}})
        env = SimpleNamespace(get_instruction=lambda: "pick cup", take_action_cnt=0, take_action=mock.Mock())
        with mock.patch("juice.model.inference.sample_vla", return_value={"A": torch.zeros(1, 5, 3)}):
            robotwin_eval(env, client, observation)
            env.take_action_cnt += 1
            robotwin_eval(env, client, observation)
        observation.assert_called_once()
        self.assertEqual(set(requests[0]["examples"][0]["images_by_camera"]), set(frames))
        expected = torch.from_numpy(t_mosaic(frames)).permute(2, 0, 1)[None].float() / 255
        torch.testing.assert_close(capture.call_args.args[0], expected, atol=0, rtol=0)
        self.assertTrue(can_defer_observations(policy.metadata))
        options = {"camera": {"collect_wrist_camera": False}, "data_type": {"rgb": False}}
        self.assertIs(policy_camera_args(options, {"camera_layout": SINGLE_TOP}), options)
        selected = policy_camera_args(options, policy.metadata)
        self.assertTrue(selected["camera"]["collect_wrist_camera"])
        self.assertTrue(selected["camera"]["collect_head_camera"])
        self.assertTrue(selected["data_type"]["rgb"])
        self.assertFalse(options["camera"]["collect_wrist_camera"])
        with self.assertRaisesRegex(ValueError, "images_by_camera"):
            policy.trajectory_images([{"image": [frames["top"]]}])

    def test_training_checkpoint_persists_layout_and_resume_keeps_it(self):
        from juice.training.checkpoint import checkpoint_payload, check_trajectory_resume
        from juice.training.config import TrainConfig

        config = {"run_name": "mosaic", "trajectory_config": "tasks.yaml", "action_dim": 3}
        mosaic = TrainConfig(**config, camera_layout=T_MOSAIC, cameras=list(MOSAIC_CAMERAS))
        single = TrainConfig(**config)
        network = make_policy().model
        with mock.patch("juice.dataloader.trajectory.loader.validate_training_sources", return_value={}):
            payload = checkpoint_payload(mosaic, network, network, network, mock.Mock(), 10)
        self.assertEqual(payload["config"]["camera_layout"], T_MOSAIC)
        self.assertEqual(payload["config"]["cameras"], MOSAIC_CAMERAS)
        check_trajectory_resume(mosaic, payload, {})
        with self.assertRaisesRegex(ValueError, "camera layout"):
            check_trajectory_resume(single, payload, {})
        old_payload = {**payload, "config": {"state_dim": 0}}
        check_trajectory_resume(single, old_payload, {})
        with self.assertRaisesRegex(ValueError, "camera layout"):
            check_trajectory_resume(mosaic, old_payload, {})

    def test_mixed_checkpoint_selects_layout_by_unnorm_key(self):
        from evaluation.simulation.benchmarks.robotwin2.environment import selected_camera_metadata
        from juice.training.checkpoint import check_trajectory_resume

        original = make_policy()
        config = {**vars(original.config), "source_camera_layouts": {"three": T_MOSAIC}}
        normalizations = {name: original.normalizations["test"] for name in ("three", "single")}
        policy = CheckpointPolicy(original.model, SimpleNamespace(**config), normalizations,
                                  original.image_encoder, original.text_encoder)
        views = {name: np.full((12, 16, 3), 15 + number, dtype=np.uint8)
                 for number, name in enumerate(MOSAIC_CAMERAS)}
        np.testing.assert_array_equal(policy.trajectory_images([{"images_by_camera": views}], "three")[0],
                                      t_mosaic(views))
        self.assertIs(policy.trajectory_images([{"image": [views["top"]]}], "single")[0], views["top"])
        self.assertEqual(selected_camera_metadata(policy.metadata, "three")["image_count"], 3)
        self.assertEqual(selected_camera_metadata(policy.metadata, "single")["image_count"], 1)
        payload = {"config": config, "trajectory_normalization": normalizations}
        current = SimpleNamespace(**config, action_normalization="hwm_affine")
        check_trajectory_resume(current, payload, normalizations)
        with self.assertRaisesRegex(ValueError, "camera layout"):
            check_trajectory_resume(SimpleNamespace(action_normalization="hwm_affine"), payload, normalizations)

    def test_actions_are_physical_and_images_follow_training_padding(self):
        policy = make_policy()
        pixels = np.full((100, 200, 3), 127, dtype=np.uint8)
        captured = {}

        def image_encoder(value):
            captured["pixels"] = value
            return torch.zeros(1, 4, 8)

        policy.image_encoder = image_encoder
        with mock.patch("juice.model.inference.sample_vla", return_value={"A": torch.ones(1, 5, 3)}):
            actions = policy.predict_action([{"image": [pixels], "lang": "pick cup", "state": [999]}])["actions"]
        np.testing.assert_allclose(actions[0], np.tile([3., 5., 7.], (5, 1)))
        expected = np.asarray(ImageOps.pad(Image.fromarray(pixels), (224, 224)))
        np.testing.assert_allclose(captured["pixels"][0].permute(1, 2, 0), expected / 255., atol=1e-7)

    def test_real_sampler_runs_on_cpu(self):
        policy = make_policy()
        actions = policy.predict_action([{"image": [np.zeros((224, 224, 3), np.uint8)],
                                          "lang": "pick cup"}])["actions"]
        self.assertEqual(actions.shape, (1, 5, 3))
        self.assertTrue(np.isfinite(actions).all())

    def test_state_uses_checkpoint_observation_normalization(self):
        policy = make_policy()
        policy.model.cfg.state_dim = 3
        contract = dict(policy.normalizations["test"])
        contract["state_normalization"] = {
            **contract, "scale": [2., 4., 5.], "shift": [1., 2., 3.],
            "semantics": "actual_observed_state_at_t_not_master_or_command"}
        policy = CheckpointPolicy(policy.model, policy.config, {"test": contract},
                                  policy.image_encoder, policy.text_encoder, steps=2)
        example = {"image": [np.zeros((224, 224, 3), np.uint8)],
                   "lang": "pick cup", "state": np.array([3., 6., 8.])}
        with mock.patch("juice.model.inference.sample_vla", return_value={"A": torch.zeros(1, 5, 3)}) as sampler:
            policy.predict_action([example])
        encoded = sampler.call_args.args[1]
        torch.testing.assert_close(encoded["state"], torch.ones(1, 3))
        self.assertTrue(encoded["state_mask"].all())
        self.assertTrue(policy.metadata["proprio_enabled"])

    def test_refuse_multiview_chinese_and_ambiguous_normalization(self):
        policy = make_policy()
        image = np.zeros((224, 224, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "single"):
            policy.predict_action([{"image": [image, image], "lang": "pick cup"}])
        with self.assertRaisesRegex(ValueError, "English"):
            policy.predict_action([{"image": [image], "lang": "拿杯子"}])
        policy.normalizations["other"] = policy.normalizations["test"]
        policy.metadata["default_unnorm_key"] = None
        with self.assertRaisesRegex(ValueError, "unnorm_key"):
            policy.predict_action([{"image": [image], "lang": "pick cup"}])
        with self.assertRaisesRegex(ValueError, "steps"):
            policy.predict_action([{"image": [image], "lang": "pick cup"}], num_ddim_steps=0)

    def test_vqa_requires_head_and_uses_answer_slots_from_zero(self):
        policy = make_policy()
        image = Image.new("RGB", (224, 224))
        with self.assertRaisesRegex(ValueError, "text head"):
            policy.answer([image], ["What color?"])
        logits = torch.zeros(1, 6, 5)
        logits[0, 0, 2], logits[0, 1, 1] = 1., 1.
        policy.text_head = lambda states: logits
        with mock.patch("juice.model.inference.sample_vla", return_value={"L": torch.zeros(1, 6, 8)}) as sampler:
            self.assertEqual(policy.answer([image], ["What color?"]), ["yes"])
        self.assertEqual(sampler.call_args.kwargs["task"], "vqa_answer")

    def test_vqa_empty_diagnostics_distinguish_eos_pad_cleanup_and_nonfinite(self):
        from juice.model.inference import decode_text_states

        states = torch.ones(5, 6, 8)
        states[4, 0, 0] = float("nan")
        logits = torch.zeros(5, 6, 5)
        logits[:, :, 1] = 1.
        logits[1, 0, 0], logits[1, 0, 1] = 2., 0.
        logits[2:4, 0, 2], logits[2:4, 0, 1] = 2., 0.
        logits[3, 0, 3], logits[3, 0, 2] = 2., 0.
        encoder = mock.Mock()
        encoder.decode.side_effect = lambda ids: "." if ids == [2] else "yes" if ids in ([3], [2, 1, 1]) else ""
        diagnostics = []
        answers = decode_text_states(states, logits, encoder, 3, diagnostics)
        self.assertEqual(answers, ["", "", "", "yes", ""])
        self.assertEqual([row["empty_reason"] for row in diagnostics],
                         ["first_eos", "special_tokens_or_whitespace", "answer_cleanup",
                          None, "nonfinite"])
        self.assertTrue(diagnostics[0]["state_finite"])
        self.assertEqual(diagnostics[0]["token_ids"], [1] * 6)
        self.assertEqual(diagnostics[2]["decoded_window_without_eos_stop"], "yes")
        self.assertEqual(decode_text_states(states, logits, encoder, 3), answers)
        json.dumps(diagnostics, allow_nan=False)

    def test_padded_model_only_returns_native_physical_actions(self):
        from juice.model.backbone import MMRiT, MMRiTConfig

        policy = make_policy()
        architecture = policy.model.cfg.to_dict()
        architecture.update(action_dim=32, action_mode="padded")
        network = MMRiT(MMRiTConfig(**architecture))
        policy = CheckpointPolicy(network, policy.config, policy.normalizations,
                                  policy.image_encoder, policy.text_encoder, steps=2)
        image = np.zeros((224, 224, 3), np.uint8)
        actions = policy.predict_action([{"image": [image], "lang": "pick cup"}])["actions"]
        self.assertEqual(actions.shape, (1, 5, 3))
        self.assertTrue(np.isfinite(actions).all())

    def test_bounded_normalization_and_missing_vqa_objective(self):
        policy = make_policy()
        policy.model.cfg.action_normalization = "bounded"
        bounds = {"mode": "bounded", "lower": [-1., -2., -3.], "upper": [1., 2., 3.],
                  "provenance": {"test": "v1"}}
        policy = CheckpointPolicy(policy.model, policy.config, {"test": bounds},
                                  policy.image_encoder, policy.text_encoder, steps=2)
        self.assertEqual(policy.metadata["action_native_dim"], 3)
        policy.text_head = lambda states: states
        policy.model.cfg.num_objectives = 12
        with self.assertRaisesRegex(ValueError, "VQA objective"):
            policy.answer([Image.new("RGB", (224, 224))], ["What color?"])


class ProtocolTest(unittest.TestCase):
    def test_numpy_round_trip_and_reject_unsafe_arrays(self):
        original = {"examples": [{"image": [np.ones((8, 8, 3), np.uint8)]}],
                    "value": np.float32(1.5)}
        restored = unpack_message(pack_message(original))
        np.testing.assert_array_equal(restored["examples"][0]["image"][0], original["examples"][0]["image"][0])
        self.assertEqual(restored["value"], original["value"])
        for array in (np.array([object()], dtype=object), np.array([1j])):
            with self.assertRaises(ValueError):
                pack_message({"bad": array})

    def test_envelope_and_invalid_requests(self):
        policy = make_policy()
        for request in ({}, {"examples": [], "shutdown": True}, {"examples": [], "extra": 1}):
            self.assertFalse(dispatch(policy, request)["ok"])
        with mock.patch.object(policy, "predict_action", return_value={"actions": np.zeros((1, 5, 3))}):
            response = dispatch(policy, {"examples": [{}], "request_id": "episode1"})
        self.assertEqual(response["request_id"], "episode1")
        self.assertEqual(response["status"], "ok")

    def test_live_websocket_handshake_and_inference(self):
        from websockets.asyncio.server import serve
        from deployment.model_server.protocol import PolicyConnection

        policy = make_policy()
        ready = threading.Event()
        state = {}

        async def handler(connection):
            await connection.send(pack_message(policy.metadata))
            async for message in connection:
                await connection.send(pack_message(dispatch(policy, unpack_message(message))))

        async def server():
            state["loop"] = asyncio.get_running_loop()
            state["stop"] = asyncio.Event()
            async with serve(handler, "127.0.0.1", 0) as listener:
                state["port"] = listener.sockets[0].getsockname()[1]
                ready.set()
                await state["stop"].wait()

        worker = threading.Thread(target=lambda: asyncio.run(server()), daemon=True)
        worker.start()
        self.assertTrue(ready.wait(10))
        try:
            with mock.patch.object(policy, "predict_action", return_value={"actions": np.zeros((1, 5, 3))}):
                client = PolicyConnection("127.0.0.1", state["port"])
                try:
                    self.assertEqual(client.metadata["framework"], "uflow")
                    self.assertTrue(client.predict_action({"examples": [{}]})["ok"])
                finally:
                    client.close()
        finally:
            state["loop"].call_soon_threadsafe(state["stop"].set)
            worker.join(10)
        self.assertFalse(worker.is_alive())


class RobotwinTest(unittest.TestCase):
    def make_client(self):
        transport = SimpleNamespace(
            metadata={"framework": "uflow", "action_chunk_size": 3,
                      "action_format": "holobrain_joint_qpos", "action_native_dim": 14,
                      "default_unnorm_key": "robotwin2_0", "available_unnorm_keys": ["robotwin2_0"]},
            predict_action=mock.Mock(return_value={"ok": True, "data": {"actions": np.arange(42).reshape(1, 3, 14)}}))
        return ModelClient(connection=transport, execute_horizon=2), transport

    def test_chunk_refresh_reset_and_no_joint_permutation(self):
        client, transport = self.make_client()
        example = {"image": [np.zeros((224, 224, 3), np.uint8)], "lang": "pick cup"}
        np.testing.assert_array_equal(client.step(example, 0), np.arange(14))
        np.testing.assert_array_equal(client.step(example, 1), np.arange(14, 28))
        client.step(example, 2)
        self.assertEqual(transport.predict_action.call_count, 2)
        reset_model(client)
        client.step(example, 0)
        self.assertEqual(transport.predict_action.call_count, 3)

    def test_lazy_image_is_captured_only_when_a_chunk_is_requested(self):
        client, transport = self.make_client()
        capture = mock.Mock(return_value=[np.zeros((4, 4, 3), np.uint8)])
        example = {"image": capture, "lang": "pick cup"}
        client.step(example, 0)
        client.step(example, 1)
        self.assertEqual(capture.call_count, 1)
        client.step(example, 2)
        self.assertEqual(capture.call_count, 2)
        self.assertIsInstance(transport.predict_action.call_args.args[0]["examples"][0]["image"], list)

    def test_partial_ik_forced_replan_captures_fresh_observation(self):
        client, _ = self.make_client()
        client.eef_solver = mock.Mock()
        client.eef_solver.solve_transition.side_effect = [(np.zeros(14), [], 1.0),
                                                          (np.zeros(14), [], 0.5),
                                                          (np.zeros(14), [], 1.0)]
        capture = mock.Mock(return_value=[np.zeros((4, 4, 3), np.uint8)])
        example = {"image": capture, "lang": "pick cup"}
        client.step(example, 0, current_qpos=np.zeros(14))
        client.transition_steps = 8
        client.step(example, 1, current_qpos=np.zeros(14))
        self.assertEqual(capture.call_count, 2)

    def test_inference_timings_accumulate_only_on_replan(self):
        client, transport = self.make_client()
        transport.predict_action.return_value["timings"] = {"t_server_forward": 0.125}
        client._simulation_timings = {"t_rpc_infer": 0.0, "t_server_forward": 0.0}
        client.start_episode(12)
        client.step({"lang": "pick cup"}, 0)
        client.step({"lang": "pick cup"}, 1)
        client.step({"lang": "pick cup"}, 2)
        self.assertEqual(client._simulation_timings["t_server_forward"], 0.25)
        self.assertGreaterEqual(client._simulation_timings["t_rpc_infer"], 0)

    def test_missing_server_timing_is_not_reported_as_zero(self):
        client, _ = self.make_client()
        client._simulation_timings = {"t_rpc_infer": 0.0, "t_server_forward": 0.0}
        client.start_episode(12)
        client.step({"lang": "pick cup"}, 0)
        self.assertIsNone(client._simulation_timings["t_server_forward"])

    def test_episode_replan_context_survives_chunk_resets(self):
        client, transport = self.make_client()
        client.start_episode(100123)
        client.step({"lang": "pick cup"}, 0)
        client.step({"lang": "pick cup"}, 1)
        client.step({"lang": "pick cup"}, 2)
        client.reset("pick cup")
        client.step({"lang": "pick cup"}, 3)
        requests = [call.args[0] for call in transport.predict_action.call_args_list]
        self.assertEqual([(request["episode_seed"], request["replan_idx"]) for request in requests],
                         [(100123, 0), (100123, 1), (100123, 2)])
        client.start_episode(100124)
        client.step({"lang": "pick cup"}, 0)
        self.assertEqual(transport.predict_action.call_args.args[0]["replan_idx"], 0)

    def test_unsupported_action_semantics_and_server_errors(self):
        client, transport = self.make_client()
        transport.metadata["action_format"] = "libero_delta_7d"
        with self.assertRaisesRegex(ValueError, "qpos"):
            ModelClient(connection=transport)
        transport.predict_action.return_value = {"ok": False, "error": {"message": "bad contract"}}
        with self.assertRaisesRegex(RuntimeError, "bad contract"):
            client.step({"image": [np.zeros((8, 8, 3), np.uint8)], "lang": "pick cup"}, 0)

    def test_robotwin_joint_representation_contract(self):
        _, transport = self.make_client()
        fields = [f"{arm}_{field}" for arm in ("left", "right")
                  for field in [*(f"joint_{number}" for number in range(1, 7)), "gripper"]]
        transport.metadata["action_contracts"] = {"robotwin2_0": {
            "fields": fields, "scale": [1] * 14,
            "semantics": "hwm_joint_target:joint:absolute_observed_joint_target"}}
        client = ModelClient(connection=transport)
        np.testing.assert_array_equal(client.step({"lang": "pick cup"}, 0), np.arange(14))

    def test_joint_trace_preserves_model_action(self):
        client, _ = self.make_client()
        observed = np.zeros(14)
        action = client.step({"lang": "pick cup"}, 0, current_qpos=observed)
        np.testing.assert_array_equal(action, np.arange(14))
        self.assertEqual(client.last_action_trace["predicted_qpos"], action.tolist())
        self.assertEqual(client.last_action_trace["commanded_qpos"], action.tolist())
        self.assertEqual(client.last_action_trace["current_qpos"], observed.tolist())

    def test_eef_state_source_is_independent_of_ik_start(self):
        client, transport = self.make_client()
        transport.predict_action.return_value = {"ok": True, "data": {"actions": np.zeros((1, 3, 16))}}
        client.eef8 = True
        client.proprio_enabled = True
        client.eef_solver = mock.Mock()
        client.eef_solver.eef8_from_joints.return_value = np.arange(16)
        client.eef_solver.eef8_to_eef7.return_value = np.zeros(14)
        client.eef_solver.solve_transition.return_value = (np.zeros(14), [], 1.0)
        actual = np.zeros(14)
        target = np.ones(14)
        client.step({"lang": "pick cup"}, 0, current_qpos=actual, state_qpos=target)
        np.testing.assert_array_equal(client.eef_solver.eef8_from_joints.call_args.args[0], target)
        np.testing.assert_array_equal(client.eef_solver.solve_transition.call_args.args[1], actual)
        self.assertEqual(client.last_action_trace["state_qpos"], target.tolist())
        self.assertEqual(client.last_action_trace["state_eef8"], list(range(16)))

    def test_eval_passes_drive_target_only_as_model_state(self):
        actual, target = np.zeros(14), np.ones(14)
        client = SimpleNamespace(eef_solver=object(), proprio_enabled=True,
                                 step=mock.Mock(return_value=np.zeros(14)))
        env = SimpleNamespace(robot=object(), get_instruction=lambda: "pick cup",
                              take_action_cnt=0, take_action=mock.Mock())
        observation = {"observation": {"head_camera": {"rgb": np.zeros((8, 8, 3), np.uint8)}},
                       "joint_action": {"vector": target}}
        with mock.patch.dict("os.environ", {"UFLOW_ROBOTWIN_STATE_SOURCE": "drive_target"}), \
                mock.patch("evaluation.simulation.benchmarks.robotwin2.adapter.observed_qpos", return_value=actual), \
                mock.patch("evaluation.simulation.benchmarks.robotwin2.adapter.trace_planner_errors"):
            robotwin_eval(env, client, observation)
        np.testing.assert_array_equal(client.step.call_args.kwargs["current_qpos"], actual)
        np.testing.assert_array_equal(client.step.call_args.kwargs["state_qpos"], target)

    def test_plugin_only_reads_head_camera(self):
        client, transport = self.make_client()
        env = SimpleNamespace(get_instruction=lambda: "pick cup", take_action_cnt=0, take_action=mock.Mock())
        observation = {"observation": {"head_camera": {"rgb": np.zeros((8, 8, 3), np.uint8)}}}
        robotwin_eval(env, client, observation)
        self.assertEqual(len(transport.predict_action.call_args.args[0]["examples"][0]["image"]), 1)
        self.assertEqual(env.take_action.call_args.kwargs["action_type"], "qpos")


class MetricsTest(unittest.TestCase):
    def test_simulation_metrics_are_separate_and_errors_do_not_count_as_failure(self):
        rows = [{"category": "simulation", "benchmark": "robotwin", "task": "pick", "episode": 0,
                 "seed": 1, "success": True, "steps": 3, "elapsed_seconds": 1.},
                {"category": "simulation", "benchmark": "robotwin", "task": "pick", "episode": 1,
                 "seed": 2, "success": False, "steps": 2, "elapsed_seconds": 2., "error": "timeout"}]
        report = summarize_episodes(rows, expected_episodes=2)
        self.assertIsNone(report["success_rate"])
        self.assertEqual(report["completed"], 1)
        self.assertIsNone(report["task_macro_success_rate"])
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["category"], "simulation")
        for invalid in (rows[:1], rows + [rows[0]], [dict(rows[0], category="vqa")],
                        [dict(rows[0], success="false")], [dict(rows[0], success=True, error="timeout")]):
            with self.assertRaises(ValueError):
                summarize_episodes(invalid, expected_episodes=2)


class EntrypointTest(unittest.TestCase):
    def test_vqa_probe_does_not_pass_reference_answers_to_policy(self):
        from evaluation.vqa.core.runner import predict_probe

        policy = SimpleNamespace(answer=mock.Mock(return_value=["yes"]))
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (8, 8)).save(Path(folder) / "sample.png")
            items = [{"question_id": 1, "question": "Is it red?", "answer": "secret reference",
                      "image_file": "sample.png"}]
            self.assertEqual(predict_probe(policy, items, folder, 1), [{"question_id": 1, "answer": "yes"}])
        self.assertEqual(policy.answer.call_args.args[1], ["Is it red?"])

    def test_vqa_scoring_rejects_simulation_and_missing_questions(self):
        from evaluation.vqa.core.metrics import score_files

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "probe_shard0.json").write_text(json.dumps({"items": [{"question_id": 1}]}))
            answers = root / "answers.json"
            answers.write_text(json.dumps({"meta": {"category": "simulation"}, "rows": []}))
            with self.assertRaisesRegex(ValueError, "VQA"):
                score_files("ai2d", root, [answers])
            answers.write_text(json.dumps({"meta": {"category": "vqa"}, "rows": []}))
            with self.assertRaisesRegex(ValueError, "cover"):
                score_files("ai2d", root, [answers])

    def test_outputs_reject_repository_bucket_and_overwrite(self):
        from evaluation.outputs import new_output

        for path in (Path(__file__).resolve().parent / "eval.json", "/horizon-bucket/robot_lab/eval.json"):
            with self.assertRaises(ValueError):
                new_output(path)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eval.json"
            with new_output(path) as output:
                output.write("{}")
            with self.assertRaises(FileExistsError):
                new_output(path)

    def test_external_driver_resolves_uflow_without_modifying_runtime(self):
        from evaluation.simulation.benchmarks.robotwin2.driver import run_driver

        source = (
            "RESULT_KEY = 'ROBOTWIN_EVAL_RESULT_ROOT'\n"
            "def eval_function_decorator(policy_name, function_name):\n"
            "    raise ValueError('unexpected legacy policy')\n"
            "def parse_args_and_config():\n"
            "    return {}\n"
            "def main(config):\n"
            "    from evaluation.simulation.benchmarks.robotwin2.adapter import get_model\n"
            "    assert eval_function_decorator('uflow', 'get_model') is get_model\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            runtime = Path(folder)
            (runtime / "script").mkdir()
            entry = runtime / "script" / "eval_policy.py"
            entry.write_text(source)
            run_driver(runtime, entry, [], runtime / "results")
            self.assertEqual(entry.read_text(), source)


if __name__ == "__main__":
    unittest.main()
