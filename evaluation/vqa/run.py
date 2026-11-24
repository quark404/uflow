"""Run native checkpoints or released JUICE profiles on read-only VQA benchmarks."""

import argparse
import os
import sys

from evaluation.vqa.core.registry import SUITES
from evaluation.vqa.core.runner import DEFAULT_PROFILE, RNG_MODES, load_profile, run_profile, score_run


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_PROFILE),
                        help="run profile; select configs/juice_release.yaml for released model directories")
    parser.add_argument("--checkpoint", help="native checkpoint file or released model directory")
    parser.add_argument("--result-root", help="writable output storage; overrides UFLOW_EVAL_RESULT_ROOT")
    parser.add_argument("--run-dir", help="exact writable run directory; shared for multi-node or resume")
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
    parser.add_argument("--gpus", default="auto", help="auto or comma-separated ordinals in visible CUDA devices")
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, help="defaults to NODE_RANK, GROUP_RANK, then 0")
    parser.add_argument("--attempt-id", help="fresh common label for all nodes in a multi-node attempt")
    parser.add_argument("--chunk-size", type=int, default=128, help="frozen on initial run")
    parser.add_argument("--stage", choices=("all", "infer", "score"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rng-mode", choices=RNG_MODES)
    parser.add_argument("--dry-run", action="store_true", help="print the resolved plan without loading assets or creating files")
    args = parser.parse_args(arguments)
    if args.stage == "score":
        if not args.run_dir or args.num_nodes != 1 or args.node_rank not in (None, 0) or args.resume:
            parser.error("--stage score requires --run-dir and a single scoring process, without --resume")
        if args.dry_run:
            from evaluation.outputs import writable_output_path

            print(f"VQA score plan: {writable_output_path(args.run_dir)}")
        else:
            score_run(args.run_dir)
        return
    rank = args.node_rank
    if rank is None:
        rank = int(os.environ.get("NODE_RANK") or os.environ.get("GROUP_RANK") or 0)
    profile = load_profile(args.config, checkpoint=args.checkpoint, result_root=args.result_root,
                           device=args.device, batch=args.batch, bench=args.bench or args.suite,
                           probe_root=args.probe_root, image_root=args.image_root, weights=args.weights,
                           append_short_answer=args.append_short_answer, rng_mode=args.rng_mode,
                           new_probe_root=args.new_probe_root, full_probe_root=args.full_probe_root,
                           canvas_policy=args.canvas_policy, canvas_buckets=args.canvas_buckets,
                           canvas_auto_extend=args.canvas_auto_extend)
    run_profile(profile, dry_run=args.dry_run, run_dir=args.run_dir, stage=args.stage, gpus=args.gpus,
                num_nodes=args.num_nodes, node_rank=rank, resume=args.resume, chunk_size=args.chunk_size,
                attempt_id=args.attempt_id)


if __name__ == "__main__":
    main()
