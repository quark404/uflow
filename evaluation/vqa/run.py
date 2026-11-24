"""Run native checkpoints or released JUICE profiles on read-only VQA benchmarks."""

import argparse
import json
import os
from pathlib import Path
import sys

from evaluation.vqa.core.registry import SUITES
from evaluation.vqa.core.runner import DEFAULT_PROFILE, RNG_MODES, load_profile, run_profile, score_run
from evaluation.vqa.core.sweep import checkpoint_specs, profile_entries, run_sweep, score_sweep


def add_profile_arguments(parser):
    parser.add_argument("--config", default=str(DEFAULT_PROFILE),
                        help="run profile; select configs/juice_release.yaml for released model directories")
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--checkpoint", action="append", help="repeat paths, or label=path for a sweep")
    checkpoints.add_argument("--checkpoints-file", help="JSON array of checkpoint paths or label=path")
    parser.add_argument("--device")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--bench", help="comma-separated benchmark names, a suite, or all (legacy eleven)")
    selection.add_argument("--suite", choices=tuple(SUITES))
    parser.add_argument("--append-short-answer", action=argparse.BooleanOptionalAction,
                        help="append the short-answer instruction to VQAv2 prompts only (default: off)")
    parser.add_argument("--probe-root", help="prepared probes containing benchmark subdirectories")
    parser.add_argument("--image-root", help="root for relative image_file paths in prepared probes")
    parser.add_argument("--new-probe-root", help="external directory containing native probes, images and masks")
    parser.add_argument("--full-probe-root", help="separate root containing rebuilt, unfiltered reference probes")
    parser.add_argument("--canvas-policy", help="bucket (default), fixed:<N>, or legacy_128")
    parser.add_argument("--canvas-buckets", help="increasing bucket sizes; default 128,256,512,768,1024")
    parser.add_argument("--canvas-auto-extend", action=argparse.BooleanOptionalAction,
                        help="round overflows up to the next multiple of 64 in bucket mode (default: off)")
    parser.add_argument("--chunk-size", type=int, default=128, help="frozen on initial run")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rng-mode", choices=RNG_MODES)


def profile_from_args(args, checkpoint):
    profile = load_profile(
        args.config, checkpoint=checkpoint, result_root=getattr(args, "result_root", None),
        device=args.device, batch=args.batch, bench=args.bench or args.suite,
        probe_root=args.probe_root, image_root=args.image_root, weights=args.weights,
        append_short_answer=args.append_short_answer, rng_mode=args.rng_mode,
        new_probe_root=args.new_probe_root, full_probe_root=args.full_probe_root,
        canvas_policy=args.canvas_policy, canvas_buckets=args.canvas_buckets,
        canvas_auto_extend=args.canvas_auto_extend)
    if args.suite or args.bench in SUITES:
        profile["suite"] = args.suite or args.bench
    return profile


def load_entries(args):
    return profile_entries(checkpoint_specs(args.checkpoint, args.checkpoints_file),
                           lambda checkpoint: profile_from_args(args, checkpoint))


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    add_profile_arguments(parser)
    parser.add_argument("--result-root", help="writable output storage; overrides UFLOW_EVAL_RESULT_ROOT")
    parser.add_argument("--run-dir", help="exact run or sweep directory; shared for multi-node or resume")
    parser.add_argument("--gpus", default="auto", help="auto or comma-separated ordinals in visible CUDA devices")
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, help="defaults to NODE_RANK, GROUP_RANK, then 0")
    parser.add_argument("--attempt-id", help="fresh common label for all nodes in a multi-node attempt")
    parser.add_argument("--stage", choices=("all", "infer", "score"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved plan without loading assets or creating files")
    parser.add_argument("--cluster-manifest", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(arguments)
    if args.cluster_manifest:
        if len(arguments) != 2:
            parser.error("--cluster-manifest uses only the frozen launch settings")
        from evaluation.vqa.core.cluster import launch

        launch(args.cluster_manifest)
        return
    if args.stage == "score":
        if not args.run_dir or args.num_nodes != 1 or args.node_rank not in (None, 0) or args.resume:
            parser.error("--stage score requires --run-dir and a single scoring process, without --resume")
        if args.dry_run:
            from evaluation.outputs import writable_output_path

            print(f"VQA score plan: {writable_output_path(args.run_dir)}")
        else:
            (score_sweep if (Path(args.run_dir) / "sweep.json").is_file() else score_run)(args.run_dir)
        return
    rank = args.node_rank
    if rank is None:
        rank = int(os.environ.get("NODE_RANK") or os.environ.get("GROUP_RANK") or 0)
    settings = dict(stage=args.stage, gpus=args.gpus, num_nodes=args.num_nodes, node_rank=rank,
                    resume=args.resume, chunk_size=args.chunk_size, attempt_id=args.attempt_id)
    specs = checkpoint_specs(args.checkpoint, args.checkpoints_file)
    if len(specs) > 1 or args.checkpoints_file or specs[0][0] is not None:
        if not args.run_dir:
            parser.error("checkpoint sweeps require --run-dir <output_root>")
        entries = profile_entries(specs, lambda checkpoint: profile_from_args(args, checkpoint))
        if args.dry_run:
            print(json.dumps({"result_dir": args.run_dir, "checkpoints": entries, **settings}, indent=2))
        else:
            run_sweep(entries, args.run_dir, **settings)
    else:
        run_profile(profile_from_args(args, specs[0][1]), dry_run=args.dry_run, run_dir=args.run_dir, **settings)


if __name__ == "__main__":
    main()
