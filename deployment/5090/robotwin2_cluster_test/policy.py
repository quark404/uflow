"""Serve one 5090 policy to clients with independent per-worker RNGs."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from functools import partial

import torch
from websockets.asyncio.server import serve

from deployment.model_server.protocol import dispatch, pack_message, unpack_message
from .config import BASE_PORT, WORKERS_PER_GPU


def make_generators(device, count, seed):
    return [torch.Generator(device=device).manual_seed(seed) for _ in range(count)]


def dispatch_for_worker(policy, generators, worker, request):
    # Called only by the single inference thread, so streams cannot be mixed.
    policy.generator = generators[worker]
    return dispatch(policy, request)


async def handler(connection, policy, generators, worker, executor):
    await connection.send(pack_message(policy.metadata))
    async for message in connection:
        try:
            request = unpack_message(message)
            response = await asyncio.get_running_loop().run_in_executor(
                executor, dispatch_for_worker, policy, generators, worker, request)
        except (ValueError, TypeError) as error:
            response = {'ok': False, 'status': 'error', 'error': {'message': str(error)}}
        await connection.send(pack_message(response))


async def serve_workers(policy, ports):
    generators = make_generators(policy.device, len(ports), seed=0)
    with ThreadPoolExecutor(max_workers=1) as executor:
        async with AsyncExitStack() as stack:
            for worker, port in enumerate(ports):
                await stack.enter_async_context(serve(
                    partial(handler, policy=policy, generators=generators, worker=worker, executor=executor),
                    '127.0.0.1', port, compression=None, max_size=64 * 1024 * 1024,
                    ping_interval=None))
            print('POLICY_READY ports=' + ','.join(map(str, ports)), flush=True)
            await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--workers', type=int, default=WORKERS_PER_GPU)
    parser.add_argument('--unnorm-key')
    args = parser.parse_args()
    from deployment.model_server.policy import CheckpointPolicy
    policy = CheckpointPolicy.from_checkpoint(
        args.checkpoint, device='cuda', weights='model', steps=20, seed=0, unnorm_key=args.unnorm_key)
    asyncio.run(serve_workers(policy, range(BASE_PORT, BASE_PORT + args.workers)))


if __name__ == '__main__':
    main()
