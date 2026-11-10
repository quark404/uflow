"""Launch one real image/text-to-action request in a RoboTwin simulator."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm-root", required=True)
    parser.add_argument("--runtime", default="/opt/RoboTwin")
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5694)
    parser.add_argument("--unnorm-key", default="robotwin2_0")
    parser.add_argument("--smoke-abc", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    common = Path(args.hwm_root) / "examples/simBenchmarks/Robotwin/eval_horizon/common"
    seed = json.loads((common / "valid_seed_cache.json").read_text())["tasks"]["demo_clean/adjust_bottle"]
    seed = seed[0] if isinstance(seed, list) else seed["seeds"][0]
    if args.dry_run:
        print(json.dumps({"simulation_started": False, "task": "adjust_bottle", "seed": seed,
                          "server": f"{args.host}:{args.port}", "unnorm_key": args.unnorm_key,
                          "cross_source": args.smoke_abc, "planned_actions": 1,
                          "result_root": args.result_root}, indent=2))
        return
    from evaluation.simulation.scripts.run_robotwin import run_driver

    os.environ.update(ROBOTWIN_SMOKE_SEED=str(seed),
                      ROBOTWIN_DISABLE_EVAL_VIDEO="1", ROBOTWIN_TEST_NUM="1")
    here = Path(__file__).resolve().parent
    run_driver(args.runtime, here / "robotwin2_smoke_driver.py",
               ["--config", str(here.parent / "configs/robotwin2.yaml"),
                "--policy_ckpt_path", "served-remotely", "--overrides",
                "--task_name", "adjust_bottle", "--task_config", "demo_clean",
                "--host", args.host, "--port", str(args.port), "--unnorm_key", args.unnorm_key,
                "--execute_horizon", "1", "--smoke_abc", str(args.smoke_abc)], args.result_root)


if __name__ == "__main__":
    main()
