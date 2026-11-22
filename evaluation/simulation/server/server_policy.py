"""Serve one checkpoint with episode-scoped inference random streams."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
import time

from deployment.model_server.protocol import pack_message, unpack_message
from evaluation.simulation.server.policy_wrapper import EpisodePolicy


def configure_determinism():
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


class ForwardTimer:
    def __init__(self, model, device):
        self.device = device
        self.active = False
        self.samples = []
        self.pending = None
        self.hooks = (model.register_forward_pre_hook(self._before),
                      model.register_forward_hook(self._after))

    def _before(self, _model, _inputs):
        if self.active:
            if self.device.type == "cuda":
                import torch

                self.pending = torch.cuda.Event(enable_timing=True)
                self.pending.record()
            else:
                self.pending = time.perf_counter()

    def _after(self, _model, _inputs, _output):
        if self.active:
            if self.device.type == "cuda":
                import torch

                end = torch.cuda.Event(enable_timing=True)
                end.record()
            else:
                end = time.perf_counter()
            self.samples.append((self.pending, end))

    def start(self):
        self.samples = []
        self.active = True

    def finish(self):
        self.active = False
        if self.device.type == "cuda":
            if not all(end.query() for _, end in self.samples):
                return None
            return sum(start.elapsed_time(end) for start, end in self.samples) / 1000
        return sum(end - start for start, end in self.samples)

    def close(self):
        for hook in self.hooks:
            hook.remove()


def dispatch(policy, request, timer=None):
    request_id = request.get("request_id", "default") if isinstance(request, dict) else "default"
    response = {"type": "inference_result", "request_id": request_id}
    try:
        allowed = {"request_id", "examples", "episode_seed", "replan_idx",
                   "unnorm_key", "num_ddim_steps", "do_sample", "use_ddim"}
        if not isinstance(request, dict) or set(request) - allowed or not request.get("examples"):
            raise ValueError("invalid inference request")
        arguments = {key: value for key, value in request.items() if key != "request_id"}
        started = time.perf_counter()
        if timer is not None:
            timer.start()
        try:
            data = policy.predict_action(**arguments)
        finally:
            forward = timer.finish() if timer is not None else None
        elapsed = time.perf_counter() - started
        timings = {"t_server_inference_wall": elapsed}
        if forward is not None:
            timings["t_server_forward"] = forward
        return {**response, "status": "ok", "ok": True, "data": data, "timings": timings}
    except (ValueError, TypeError, KeyError, RuntimeError) as error:
        return {**response, "status": "error", "ok": False, "error": {"message": str(error)}}


async def serve_policy(policy, host, port):
    from websockets.asyncio.server import serve
    import torch

    wrapped = EpisodePolicy(policy)
    model = getattr(policy, "model", None)
    timer = ForwardTimer(model, policy.device) if isinstance(model, torch.nn.Module) else None
    with ThreadPoolExecutor(max_workers=1) as executor:
        async def handler(connection):
            await connection.send(pack_message(policy.metadata))
            async for message in connection:
                try:
                    request = unpack_message(message)
                    result = await asyncio.get_running_loop().run_in_executor(
                        executor, partial(dispatch, wrapped, request, timer))
                except (ValueError, TypeError) as error:
                    result = {"status": "error", "ok": False, "error": {"message": str(error)}}
                await connection.send(pack_message(result))

        try:
            async with serve(handler, host, port, compression=None, max_size=64 * 1024 * 1024,
                             ping_interval=None):
                print(f"POLICY_READY host={host} port={port}", flush=True)
                await asyncio.Future()
        finally:
            if timer is not None:
                timer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"), default="model")
    parser.add_argument("--unnorm-key")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5694)
    args = parser.parse_args()
    configure_determinism()
    from juice.model.inference import CheckpointPolicy

    policy = CheckpointPolicy.from_checkpoint(args.checkpoint, device=args.device,
                                              weights=args.weights, steps=args.steps,
                                              unnorm_key=args.unnorm_key)
    asyncio.run(serve_policy(policy, args.host, args.port))


if __name__ == "__main__":
    main()
