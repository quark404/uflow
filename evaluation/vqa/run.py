"""Run native checkpoints or released JUICE profiles on read-only VQA benchmarks."""

import argparse
import sys

from evaluation.vqa.core.runner import DEFAULT_PROFILE, load_profile, run_profile


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_PROFILE),
                        help="run profile; select configs/juice_release.yaml for released model directories")
    parser.add_argument("--checkpoint", help="native checkpoint file or released model directory")
    parser.add_argument("--result-root", help="writable output storage; overrides UFLOW_EVAL_RESULT_ROOT")
    parser.add_argument("--device")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"))
    parser.add_argument("--bench", help="comma-separated benchmark names, or all eleven; VQAv2 is n1000 only")
    parser.add_argument("--append-short-answer", action=argparse.BooleanOptionalAction,
                        help="append the short-answer instruction to VQAv2 prompts only (default: off)")
    parser.add_argument("--probe-root", help="prepared probes containing benchmark subdirectories")
    parser.add_argument("--image-root", help="root for relative image_file paths in prepared probes")
    parser.add_argument("--dry-run", action="store_true", help="print resolved config/commands without creating files")
    args = parser.parse_args(arguments)
    profile = load_profile(args.config, checkpoint=args.checkpoint, result_root=args.result_root,
                           device=args.device, batch=args.batch, bench=args.bench,
                           probe_root=args.probe_root, image_root=args.image_root, weights=args.weights,
                           append_short_answer=args.append_short_answer)
    run_profile(profile, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
