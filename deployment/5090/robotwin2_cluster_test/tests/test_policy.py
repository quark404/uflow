"""Tests for 5090 shared-policy worker isolation. Last modified: 2026-11-17."""

import asyncio
import importlib
import socket
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import torch
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

policy_module = importlib.import_module('deployment.5090.robotwin2_cluster_test.policy')
dispatch_for_worker, handler, make_generators, serve_workers = (
    policy_module.dispatch_for_worker, policy_module.handler, policy_module.make_generators, policy_module.serve_workers)
from deployment.model_server.protocol import pack_message, unpack_message


class SharedPolicyTest(unittest.TestCase):
    def test_interleaved_workers_preserve_independent_rng_streams(self):
        class FakePolicy:
            device = torch.device('cpu')

            def predict_action(self, examples):
                return {'actions': torch.rand(3, generator=self.generator).tolist()}

        policy = FakePolicy()
        generators = make_generators(policy.device, 5, seed=0)
        req = {'examples': [{}]}
        first = dispatch_for_worker(policy, generators, 0, req)['data']['actions']
        other = dispatch_for_worker(policy, generators, 1, req)['data']['actions']
        second = dispatch_for_worker(policy, generators, 0, req)['data']['actions']
        reference = torch.Generator().manual_seed(0)
        self.assertEqual(first, torch.rand(3, generator=reference).tolist())
        self.assertEqual(other, first)
        self.assertEqual(second, torch.rand(3, generator=reference).tolist())


class SharedServerTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_worker_servers_serialize_simultaneous_inference(self):
        started = threading.Event()
        second_started = threading.Event()
        release = threading.Event()

        class FakePolicy:
            device = torch.device('cpu')
            metadata = {'checkpoint': '/fixed'}
            calls = 0

            def predict_action(self, examples):
                self.calls += 1
                if self.calls == 1:
                    started.set()
                    if not release.wait(5):
                        raise RuntimeError('test did not release inference')
                else:
                    second_started.set()
                return {'actions': torch.rand(3, generator=self.generator).tolist()}

        sockets = [socket.socket(), socket.socket()]
        try:
            for sock in sockets:
                sock.bind(('127.0.0.1', 0))
            ports = [sock.getsockname()[1] for sock in sockets]
        finally:
            for sock in sockets:
                sock.close()
        task = asyncio.create_task(serve_workers(FakePolicy(), ports))
        try:
            for _ in range(100):
                try:
                    first = await connect(f'ws://127.0.0.1:{ports[0]}', proxy=None)
                    break
                except ConnectionRefusedError:
                    await asyncio.sleep(.01)
            else:
                self.fail('worker servers did not start')
            async with first:
                await first.recv()
                async with connect(f'ws://127.0.0.1:{ports[1]}', proxy=None) as second:
                    await second.recv()
                    await first.send(pack_message({'examples': [{}]}))
                    self.assertTrue(await asyncio.to_thread(started.wait, 3))
                    await second.send(pack_message({'examples': [{}]}))
                    self.assertFalse(await asyncio.to_thread(second_started.wait, .2))
                    release.set()
                    first_result, second_result = await asyncio.gather(first.recv(), second.recv())
                    self.assertEqual(unpack_message(first_result)['data']['actions'],
                                     unpack_message(second_result)['data']['actions'])
                    self.assertTrue(second_started.is_set())
        finally:
            release.set()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

    async def test_handshake_remains_responsive_while_inference_is_busy(self):
        started = threading.Event()
        release = threading.Event()
        ready = threading.Event()
        state = {}

        class FakePolicy:
            device = torch.device('cpu')
            metadata = {'checkpoint': '/fixed'}

            def predict_action(self, examples):
                started.set()
                if not release.wait(5):
                    raise RuntimeError('test did not release inference')
                return {'actions': [1]}

        policy = FakePolicy()
        generators = make_generators(policy.device, 1, seed=0)

        async def server():
            state['loop'] = asyncio.get_running_loop()
            state['stop'] = asyncio.Event()
            with ThreadPoolExecutor(max_workers=1) as executor:
                async with serve(partial(handler, policy=policy, generators=generators,
                                         worker=0, executor=executor), '127.0.0.1', 0) as listener:
                    state['port'] = listener.sockets[0].getsockname()[1]
                    ready.set()
                    await state['stop'].wait()

        thread = threading.Thread(target=lambda: asyncio.run(server()), daemon=True)
        thread.start()
        try:
            self.assertTrue(await asyncio.to_thread(ready.wait, 3))
            uri = f"ws://127.0.0.1:{state['port']}"
            async with connect(uri, proxy=None) as first:
                self.assertEqual(unpack_message(await first.recv()), policy.metadata)
                await first.send(pack_message({'examples': [{}]}))
                self.assertTrue(await asyncio.to_thread(started.wait, 3))
                async with connect(uri, proxy=None, open_timeout=0.5) as second:
                    metadata = await asyncio.wait_for(second.recv(), timeout=0.5)
                    self.assertEqual(unpack_message(metadata), policy.metadata)
                release.set()
                self.assertTrue(unpack_message(await first.recv())['ok'])
        finally:
            release.set()
            if ready.is_set():
                state['loop'].call_soon_threadsafe(state['stop'].set)
            await asyncio.to_thread(thread.join, 6)
            self.assertFalse(thread.is_alive())

    async def test_per_worker_stream_survives_client_reconnection(self):
        class FakePolicy:
            device = torch.device('cpu')
            metadata = {'checkpoint': '/fixed'}

            def predict_action(self, examples):
                return {'actions': torch.rand(3, generator=self.generator).tolist()}

        policy = FakePolicy()
        generators = make_generators(policy.device, 2, seed=0)
        with ThreadPoolExecutor(max_workers=1) as executor:
            async with serve(partial(handler, policy=policy, generators=generators, worker=0,
                                     executor=executor), '127.0.0.1', 0) as a, \
                       serve(partial(handler, policy=policy, generators=generators, worker=1,
                                     executor=executor), '127.0.0.1', 0) as b:
                async def query(server):
                    port = server.sockets[0].getsockname()[1]
                    async with connect(f'ws://127.0.0.1:{port}', proxy=None) as conn:
                        self.assertEqual(unpack_message(await conn.recv()), policy.metadata)
                        await conn.send(pack_message({'examples': [{}]}))
                        return unpack_message(await conn.recv())['data']['actions']

                first, other = await asyncio.gather(query(a), query(b))
                self.assertEqual(first, other)
                second = await query(a)
                reference = torch.Generator().manual_seed(0)
                torch.rand(3, generator=reference)
                self.assertEqual(second, torch.rand(3, generator=reference).tolist())


if __name__ == '__main__':
    unittest.main()
