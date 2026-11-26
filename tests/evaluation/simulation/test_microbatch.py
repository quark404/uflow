"""Policy microbatch scheduling and independent streams. Last modified: 2026-11-25."""

import asyncio
import socket
import unittest
from unittest import mock

import numpy as np
import torch
from websockets.asyncio.client import connect

from deployment.model_server.protocol import pack_message, unpack_message
from evaluation.simulation.server.server_policy import dispatch_batch, serve_policy
from evaluation.simulation.server.policy_wrapper import EpisodePolicy
from juice.model.inference import CheckpointPolicy
from juice.utils.mosaic import MOSAIC_CAMERAS, T_MOSAIC


class BatchPolicy:
    device = torch.device("cpu")
    metadata = {"mock": True}

    def __init__(self):
        self.batches = []

    def predict_action(self, examples, *, generator, **kwargs):
        self.batches.append([example["lang"] for example in examples])
        generators = generator if isinstance(generator, list) else [generator]
        return {"actions": np.stack([torch.randn(3, generator=item).numpy() for item in generators])}


class MosaicBatchPolicy(BatchPolicy):
    camera_layout = T_MOSAIC
    metadata = {"camera_layout": T_MOSAIC, "cameras": list(MOSAIC_CAMERAS)}

    def predict_action(self, examples, *, generator, **kwargs):
        result = super().predict_action(examples, generator=generator, **kwargs)
        images = CheckpointPolicy.trajectory_images(self, examples)
        result["pixels"] = np.stack([image[180, [56, 168], 0] for image in images])
        return result


class MicrobatchTest(unittest.IsolatedAsyncioTestCase):
    async def exercise_server(self, maximum, *, mosaic=False):
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        policy = MosaicBatchPolicy() if mosaic else BatchPolicy()
        server = asyncio.create_task(serve_policy(policy, "127.0.0.1", port,
                                                   max_batch_size=maximum, batch_wait_ms=80))
        connections = []
        try:
            for attempt in range(100):
                try:
                    connections.append(await connect(f"ws://127.0.0.1:{port}", proxy=None))
                    break
                except OSError:
                    await asyncio.sleep(.01)
            else:
                self.fail("server did not start")
            for _ in range(3):
                connections.append(await connect(f"ws://127.0.0.1:{port}", proxy=None))
            headers = await asyncio.gather(*(connection.recv() for connection in connections))
            self.assertTrue(all(unpack_message(header) == policy.metadata for header in headers))
            requests = [{"request_id": str(index), "episode_seed": 100 + index, "replan_idx": index,
                         "examples": [{"lang": "pick " + "object " * (index + 1)}]}
                        for index in range(4)]
            if mosaic:
                for index, request in enumerate(requests):
                    request["examples"][0]["images_by_camera"] = {
                        "right_wrist": np.full((30, 40, 3), 100 + index, np.uint8),
                        "left_wrist": np.full((30, 40, 3), 80 + index, np.uint8),
                        "top": np.full((30, 40, 3), 10, np.uint8)}
            await asyncio.gather(*(connection.send(pack_message(request))
                                   for connection, request in zip(connections, requests)))
            responses = [unpack_message(data) for data in await asyncio.gather(
                *(connection.recv() for connection in connections))]
            for index, response in enumerate(responses):
                seed = (100 + index + index * 0x9E3779B97F4A7C15) % (1 << 63)
                expected = torch.randn(3, generator=torch.Generator().manual_seed(seed)).numpy()
                np.testing.assert_array_equal(response["data"]["actions"][0], expected)
                if mosaic:
                    np.testing.assert_array_equal(response["data"]["pixels"][0], [80 + index, 100 + index])
                self.assertEqual(response["request_id"], str(index))
                self.assertEqual(response["timings"]["server_batch_size"], maximum)
                self.assertGreaterEqual(response["timings"]["t_server_queue_wait"], 0)
            self.assertEqual([len(batch) for batch in policy.batches], [maximum] * (4 // maximum))
        finally:
            await asyncio.gather(*(connection.close() for connection in connections))
            server.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await server

    async def test_full_batch_preserves_independent_streams(self):
        await self.exercise_server(4)

    async def test_named_rgb_can_microbatch_four_requests(self):
        await self.exercise_server(4, mosaic=True)

    async def test_batch_size_one_is_serial(self):
        await self.exercise_server(1)

    async def test_partial_batch_leaves_after_timeout(self):
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        policy = BatchPolicy()
        server = asyncio.create_task(serve_policy(policy, "127.0.0.1", port, batch_wait_ms=30))
        try:
            for _ in range(100):
                try:
                    connection = await connect(f"ws://127.0.0.1:{port}", proxy=None)
                    break
                except OSError:
                    await asyncio.sleep(.01)
            async with connection:
                await connection.recv()
                await connection.send(pack_message({"examples": [{"lang": "short"}],
                                                    "episode_seed": 1, "replan_idx": 0}))
                result = unpack_message(await asyncio.wait_for(connection.recv(), 1))
                self.assertEqual(result["timings"]["server_batch_size"], 1)
                self.assertGreaterEqual(result["timings"]["t_server_queue_wait"], .02)
        finally:
            server.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await server


class EncodingTest(unittest.TestCase):
    def test_action_targets_match_sampler_in_batch_and_serial(self):
        from juice.dataloader.trajectory.common.normalization import denormalize_action
        from juice.model.vla_sampling import sample_vla
        from tests.evaluation.simulation.test_simulation_eval import make_policy

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            policy = make_policy()
        wrapped = EpisodePolicy(policy)
        requests = [{"request_id": str(index), "episode_seed": 13 + index, "replan_idx": index,
                     "examples": [{"lang": "pick " * (index + 1),
                                   "image": [np.full((8, 8, 3), index * 30, dtype=np.uint8)]}]}
                    for index in range(4)]
        examples = [request["examples"][0] for request in requests]
        encoded = policy._encode(policy.trajectory_images(examples, "test"),
                                 [example["lang"] for example in examples],
                                 domain="trajectory", native_dim=3)
        outputs = {}
        for target in ("x", "v"):
            with self.subTest(target=target):
                policy.action_prediction_target = target
                reference = sample_vla(
                    policy.model, encoded, task="action_policy", steps=policy.steps,
                    generator=[wrapped.generator(request["episode_seed"], request["replan_idx"])
                               for request in requests],
                    noise_scales={"V": policy.config.noise_scale, "L": policy.config.text_noise_scale,
                                  "A": policy.config.action_noise_scale},
                    action_prediction_target=target)
                expected = denormalize_action(reference["A"].float(), policy.normalizations["test"]).numpy()
                responses = dispatch_batch(wrapped, requests)
                self.assertTrue(all(response["ok"] and response["timings"]["server_batch_size"] == 4
                                    for response in responses))
                batched = np.concatenate([response["data"]["actions"] for response in responses])
                singles = [wrapped.predict_action(**{key: value for key, value in request.items()
                                                     if key != "request_id"})["actions"][0]
                           for request in requests]
                np.testing.assert_allclose(batched, expected, atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(batched, singles, atol=1e-5, rtol=1e-5)
                outputs[target] = batched
        self.assertFalse(np.allclose(outputs["x"], outputs["v"]))

    def test_batch_keeps_each_state_with_its_request(self):
        from tests.evaluation.simulation.test_simulation_eval import make_policy

        policy = make_policy()
        policy.model.cfg.state_dim = 3
        contract = dict(policy.normalizations["test"])
        contract["state_normalization"] = {
            **contract, "scale": [2., 4., 5.], "shift": [1., 2., 3.],
            "semantics": "actual_observed_state_at_t_not_master_or_command"}
        policy.normalizations["test"] = contract
        requests = [{"episode_seed": index, "replan_idx": 0,
                     "examples": [{"lang": "pick cup", "image": [np.zeros((8, 8, 3), np.uint8)],
                                   "state": [1 + 2 * index, 2 + 4 * index, 3 + 5 * index]}]}
                    for index in range(4)]
        result = {"A": torch.zeros(4, 5, 3)}
        with mock.patch("juice.model.inference.sample_vla", return_value=result) as sampler:
            EpisodePolicy(policy).predict_batch(requests)
        states = sampler.call_args.args[1]["state"]
        torch.testing.assert_close(states, torch.arange(4).float()[:, None].expand(4, 3))

    def test_variable_length_tokens_and_images_remain_isolated(self):
        from juice.model.representations import TextBatch
        from tests.evaluation.simulation.test_simulation_eval import make_policy

        policy = make_policy()
        requests = [{"episode_seed": 13 + index, "replan_idx": index,
                     "examples": [{"lang": "pick " * (index + 1),
                                   "image": [np.full((8, 8, 3), index * 30, dtype=np.uint8)]}]}
                    for index in range(4)]

        def tokenize(texts):
            ids = torch.zeros(len(texts), 6, dtype=torch.long)
            for index, text in enumerate(texts):
                length = len(text.split())
                ids[index, :length] = torch.arange(2, 2 + length)
                ids[index, length] = 1
            return TextBatch.from_ids(ids, ids.ne(0))

        def image_encoder(pixels):
            return pixels.mean((1, 2, 3))[:, None, None].expand(-1, 4, 8)

        policy.text_encoder.tokenize = tokenize
        policy.image_encoder = image_encoder
        captured = []
        from juice.model.inference import sample_vla

        def observe(model, encoded, **kwargs):
            captured.append((encoded["instruction_mask"].clone(), encoded["current_vision"].clone()))
            return sample_vla(model, encoded, **kwargs)

        wrapped = EpisodePolicy(policy)
        with mock.patch("juice.model.inference.sample_vla", side_effect=observe):
            batched = wrapped.predict_batch(requests)["actions"]
            singles = [wrapped.predict_action(**request)["actions"][0] for request in requests]
        self.assertEqual(captured[0][0].sum(1).tolist(), [2, 3, 4, 5])
        for index in range(4):
            torch.testing.assert_close(captured[0][0][index], captured[index + 1][0][0])
            torch.testing.assert_close(captured[0][1][index], captured[index + 1][1][0])
            np.testing.assert_allclose(batched[index], singles[index], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
