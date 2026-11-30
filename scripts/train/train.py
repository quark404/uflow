"""Train uflow with one configuration file; see docs/train.md.

The global batch must equal micro_batch_size x grad_accum_steps x world_size.
--set accepts KEY=VALUE YAML overrides. --resume restores model, AdamW, EMA
and step, while reloading and filtering the configured data.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from juice.training.cli import parse_config_overrides
from juice.training.config import TrainConfig
from juice.training.engine import train, training_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="replace config keys")
    ap.add_argument("--resume", default=None, help="training checkpoint to continue from")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps (for tests)")
    ap.add_argument("--dry-run", action="store_true", help="describe configuration and state memory without training")
    ap.add_argument("--world-size", type=int, default=None, help="planned GPU count for --dry-run only")
    ap.add_argument("--training-world-size", type=int, default=None,
                    help="GPU training ranks after CPU-only preparation by all launched ranks")
    args = ap.parse_args()
    if args.world_size is not None and not args.dry_run:
        ap.error("--world-size is only for --dry-run; use torchrun to launch distributed training")
    if args.dry_run and args.resume:
        ap.error("--dry-run describes the configuration, not checkpoint compatibility; omit --resume")
    if args.dry_run and args.training_world_size is not None:
        ap.error("--training-world-size is for execution; use --world-size for --dry-run")

    overrides = parse_config_overrides(args.set)
    max_steps = args.max_steps
    verified = None
    lock = os.environ.get("JUICE_RECIPE_LOCK")
    if lock:
        from scripts.launch.train_recipe import load_worker_recipe, worker_runtime

        runtime = worker_runtime()
        if runtime and (overrides or max_steps is not None):
            ap.error("cannot change the accepted locked runtime settings")
        if not runtime:
            runtime = {"overrides": overrides, "max_steps": max_steps}
        config, cfg, locked_world, verified = load_worker_recipe(
            Path(lock), os.environ["JUICE_RECIPE_PROFILE"], os.environ["JUICE_RECIPE_DIGEST"], runtime=runtime)
        max_steps = runtime.get("max_steps")
        if Path(args.config).resolve() != config:
            ap.error("a locked recipe cannot be replaced by another configuration")
        requested_world = args.world_size if args.dry_run else args.training_world_size
        if requested_world is None:
            requested_world = int(os.environ.get("WORLD_SIZE", "1"))
        if requested_world != locked_world:
            ap.error("training world size differs from the accepted recipe profile")
    else:
        cfg = TrainConfig.from_yaml(args.config, **overrides)
    if args.dry_run:
        world_size = args.world_size if args.world_size is not None else int(os.environ.get("WORLD_SIZE", "1"))
        summary = training_summary(cfg, world_size)
        if max_steps is not None:
            summary["max_steps"] = max_steps
        print(json.dumps(summary, indent=2))
        return
    try:
        cfg.validate_training_monitoring(locked=verified is not None)
    except ValueError as error:
        ap.error(str(error))
    train(cfg, resume=args.resume, max_steps=max_steps,
          **({"training_world_size": args.training_world_size} if args.training_world_size is not None else {}),
          **({"verified": verified} if verified is not None else {}))


if __name__ == "__main__":
    main()
