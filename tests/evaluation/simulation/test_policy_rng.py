"""Episode-scoped policy random streams. Last modified: 2026-11-22."""

import asyncio
import os
import socket
import subprocess
import sys
import threading
import time
import unittest

import numpy as np
import torch

from evaluation.simulation.server.policy_wrapper import EpisodePolicy
from evaluation.simulation.server.server_policy import dispatch


class FakePolicy:
    device = torch.device("cpu")

    def predict_action(self, examples, *, generator):
        return torch.randn((len(examples), 8), generator=generator)


class PolicyRngTest(unittest.TestCase):
    def test_server_enables_deterministic_cuda_algorithms(self):
        environment = dict(os.environ)
        environment.pop("CUBLAS_WORKSPACE_CONFIG", None)
        command = ("import os, torch; "
                   "from evaluation.simulation.server.server_policy import configure_determinism; "
                   "configure_determinism(); "
                   "assert torch.are_deterministic_algorithms_enabled(); "
                   "assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'")
        subprocess.run([sys.executable, "-c", command], env=environment, check=True)

    def test_episode_stream_is_independent_of_worker_and_request_order(self):
        first, second = EpisodePolicy(FakePolicy()), EpisodePolicy(FakePolicy())
        expected = first.predict_action([{}], episode_seed=100123, replan_idx=4)
        first.predict_action([{}], episode_seed=123, replan_idx=0)
        actual = second.predict_action([{}], episode_seed=100123, replan_idx=4)
        self.assertTrue(torch.equal(expected, actual))
        changed = second.predict_action([{}], episode_seed=100123, replan_idx=5)
        self.assertFalse(torch.equal(expected, changed))

    def test_rng_does_not_consume_torch_global_state(self):
        torch.manual_seed(456)
        before = torch.random.get_rng_state()
        EpisodePolicy(FakePolicy()).predict_action([{}], episode_seed=10, replan_idx=2)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_wire_dispatch_requires_episode_context(self):
        policy = EpisodePolicy(FakePolicy())
        response = dispatch(policy, {"examples": [{}], "episode_seed": 1, "replan_idx": 2})
        self.assertTrue(response["ok"])
        self.assertGreaterEqual(response["timings"]["t_server_inference_wall"], 0)
        self.assertEqual(dispatch(policy, {"examples": [{}]})["status"], "error")

    def test_forward_timer_accumulates_only_model_calls(self):
        from evaluation.simulation.server.server_policy import ForwardTimer

        model = torch.nn.Linear(2, 2)
        timer = ForwardTimer(model, torch.device("cpu"))
        timer.start()
        model(torch.ones(1, 2))
        model(torch.ones(1, 2))
        self.assertEqual(len(timer.samples), 2)
        self.assertGreaterEqual(timer.finish(), 0)
        timer.close()

    def test_real_cpu_policy_uses_the_episode_generator(self):
        from tests.evaluation.simulation.test_simulation_eval import make_policy

        model = make_policy()
        first, second = EpisodePolicy(model), EpisodePolicy(model)
        examples = [{"image": [np.zeros((224, 224, 3), dtype=np.uint8)], "lang": "pick cup"}]
        expected = first.predict_action(examples, episode_seed=100123, replan_idx=4)["actions"]
        first.predict_action(examples, episode_seed=1, replan_idx=0)
        actual = second.predict_action(examples, episode_seed=100123, replan_idx=4)["actions"]
        np.testing.assert_array_equal(expected, actual)

    def test_clients_send_episode_stream_through_websocket(self):
        from evaluation.simulation.benchmarks.robotwin2.adapter import ModelClient
        from evaluation.simulation.server.server_policy import serve_policy

        class WirePolicy:
            device = torch.device("cpu")
            metadata = {"framework": "uflow", "action_chunk_size": 3,
                        "action_format": "holobrain_joint_qpos", "action_native_dim": 14,
                        "default_unnorm_key": "robotwin2_0", "available_unnorm_keys": ["robotwin2_0"]}

            def predict_action(self, examples, *, generator, **kwargs):
                return {"actions": torch.randn((1, 3, 14), generator=generator).numpy()}

        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        loop = asyncio.new_event_loop()
        task = loop.create_task(serve_policy(WirePolicy(), "127.0.0.1", port))

        def serve():
            try:
                loop.run_until_complete(task)
            except asyncio.CancelledError:
                pass
            finally:
                loop.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        clients = []
        try:
            deadline = time.monotonic() + 10
            while True:
                try:
                    clients.append(ModelClient(port=port, execute_horizon=1))
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)
            clients.append(ModelClient(port=port, execute_horizon=1))
            first, second = clients
            first.start_episode(100123)
            second.start_episode(99)
            second.step({"lang": "pick cup"}, 0)
            expected = first.step({"lang": "pick cup"}, 0)
            second.start_episode(100123)
            actual = second.step({"lang": "pick cup"}, 0)
            np.testing.assert_array_equal(expected, actual)
            expected = first.step({"lang": "pick cup"}, 1)
            actual = second.step({"lang": "pick cup"}, 1)
            np.testing.assert_array_equal(expected, actual)
        finally:
            for client in clients:
                client.close()
            loop.call_soon_threadsafe(task.cancel)
            thread.join(10)
        self.assertFalse(thread.is_alive())


class PolicyConcurrencyTest(unittest.IsolatedAsyncioTestCase):
    async def test_busy_server_serializes_inference_and_accepts_reconnections(self):
        from websockets.asyncio.client import connect
        from deployment.model_server.protocol import pack_message, unpack_message
        from evaluation.simulation.server.server_policy import serve_policy

        started = threading.Event()
        second_started = threading.Event()
        release = threading.Event()

        class BlockingPolicy:
            device = torch.device("cpu")
            metadata = {"checkpoint": "/fixed"}
            calls = 0

            def predict_action(self, examples, *, generator):
                self.calls += 1
                if self.calls == 1:
                    started.set()
                    if not release.wait(5):
                        raise RuntimeError("test did not release inference")
                else:
                    second_started.set()
                return {"actions": torch.rand(3, generator=generator).tolist()}

        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        task = asyncio.create_task(serve_policy(BlockingPolicy(), "127.0.0.1", port))
        request = pack_message({"examples": [{}], "episode_seed": 123, "replan_idx": 0})
        uri = f"ws://127.0.0.1:{port}"
        try:
            for _ in range(100):
                try:
                    first = await connect(uri, proxy=None)
                    break
                except OSError:
                    await asyncio.sleep(0.01)
            else:
                self.fail("policy server did not start")
            async with first:
                self.assertEqual(unpack_message(await first.recv()), {"checkpoint": "/fixed"})
                await first.send(request)
                self.assertTrue(await asyncio.to_thread(started.wait, 3))
                async with connect(uri, proxy=None, open_timeout=1) as second:
                    self.assertEqual(unpack_message(await asyncio.wait_for(second.recv(), 1)),
                                     {"checkpoint": "/fixed"})
                    await second.send(request)
                    self.assertFalse(await asyncio.to_thread(second_started.wait, 0.2))
                    release.set()
                    first_result, second_result = await asyncio.gather(first.recv(), second.recv())
                    self.assertTrue(second_started.is_set())
                    self.assertEqual(unpack_message(first_result)["data"],
                                     unpack_message(second_result)["data"])
            async with connect(uri, proxy=None) as reconnected:
                await reconnected.recv()
                await reconnected.send(request)
                self.assertEqual(unpack_message(await reconnected.recv())["data"],
                                 unpack_message(first_result)["data"])
        finally:
            release.set()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task


if __name__ == "__main__":
    unittest.main()
