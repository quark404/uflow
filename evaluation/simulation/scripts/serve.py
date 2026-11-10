"""Serve physical action chunks to simulator clients; no simulator is loaded."""

import argparse
import asyncio

from evaluation.simulation.protocol import dispatch, pack_message, unpack_message


async def serve_policy(policy, host, port):
    from websockets.asyncio.server import serve

    async def handler(connection):
        await connection.send(pack_message(policy.metadata))
        async for message in connection:
            try:
                request = unpack_message(message)
                response = dispatch(policy, request)
            except (ValueError, TypeError) as error:
                response = {"ok": False, "status": "error", "error": {"message": str(error)}}
            await connection.send(pack_message(response))

    async with serve(handler, host, port, compression=None, max_size=64 * 1024 * 1024, ping_interval=None):
        print(f"uflow simulation policy listening on {host}:{port}", flush=True)
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--unnorm-key", required=True, help="training source present in checkpoint normalization")
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"), default="ema")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5694)
    args = parser.parse_args()
    from evaluation.policy import CheckpointPolicy

    policy = CheckpointPolicy.from_checkpoint(args.checkpoint, device=args.device, weights=args.weights,
                                              steps=args.steps, seed=args.seed, unnorm_key=args.unnorm_key)
    if policy.model.cfg.state_dim:
        raise ValueError("simulation serving currently supports image/language policies without state conditioning")
    asyncio.run(serve_policy(policy, args.host, args.port))


if __name__ == "__main__":
    main()
