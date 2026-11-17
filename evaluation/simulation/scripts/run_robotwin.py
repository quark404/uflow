"""Bridge an external RoboTwin/HWM evaluation driver to the uflow plugin."""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

from evaluation.outputs import writable_output_path


def run_driver(runtime, entrypoint, driver_args, result_root):
    runtime, entrypoint = Path(runtime).resolve(), Path(entrypoint).resolve()
    upstream_path = runtime / "script" / "eval_policy.py"
    if not upstream_path.is_file() or not entrypoint.is_file():
        raise FileNotFoundError("supply the installed RoboTwin runtime and its evaluation driver")
    if "ROBOTWIN_EVAL_RESULT_ROOT" not in upstream_path.read_text():
        raise ValueError("use an output-root-aware HWM RoboTwin runtime; do not write results beside bucket checkpoints")
    result_root = writable_output_path(result_root)
    result_root.mkdir(parents=True, exist_ok=False)
    previous_path, previous_module = list(sys.path), sys.modules.get("eval_policy")
    sys.path[:0] = [str(runtime / "script"), str(runtime), str(entrypoint.parent)]
    spec = importlib.util.spec_from_file_location("eval_policy", upstream_path)
    upstream = importlib.util.module_from_spec(spec)
    sys.modules["eval_policy"] = upstream
    previous_directory, previous_args = Path.cwd(), sys.argv
    previous_result_root = os.environ.get("ROBOTWIN_EVAL_RESULT_ROOT")
    os.environ["ROBOTWIN_EVAL_RESULT_ROOT"] = str(result_root)
    os.chdir(runtime)
    try:
        spec.loader.exec_module(upstream)
        original = upstream.eval_function_decorator

        def resolve(policy_name, function_name):
            if policy_name != "uflow":
                return original(policy_name, function_name)
            from evaluation.simulation.benchmark import robotwin2

            return getattr(robotwin2, function_name)

        upstream.eval_function_decorator = resolve
        sys.argv = [str(entrypoint), *driver_args]
        if entrypoint == upstream_path:
            upstream.main(upstream.parse_args_and_config())
        else:
            import runpy

            runpy.run_path(str(entrypoint), run_name="__main__")
    finally:
        os.chdir(previous_directory)
        sys.argv = previous_args
        sys.path[:] = previous_path
        if previous_module is None:
            sys.modules.pop("eval_policy", None)
        else:
            sys.modules["eval_policy"] = previous_module
        if previous_result_root is None:
            os.environ.pop("ROBOTWIN_EVAL_RESULT_ROOT", None)
        else:
            os.environ["ROBOTWIN_EVAL_RESULT_ROOT"] = previous_result_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--driver", required=True, help="installed RoboTwin eval_policy.py or HWM eval_policy_cached.py")
    parser.add_argument("--result-root", required=True, help="new writable directory outside the repository/bucket")
    parser.add_argument("--dry-run", action="store_true", help="print bridge plan without importing any simulator")
    args, driver_args = parser.parse_known_args()
    if driver_args[:1] == ["--"]:
        driver_args = driver_args[1:]
    if args.dry_run:
        print({"runtime": args.runtime, "driver": args.driver, "plugin": "evaluation.simulation.benchmark.robotwin2",
               "result_root": args.result_root, "driver_args": driver_args, "simulation_started": False})
        return
    run_driver(args.runtime, args.driver, driver_args, args.result_root)


if __name__ == "__main__":
    main()
