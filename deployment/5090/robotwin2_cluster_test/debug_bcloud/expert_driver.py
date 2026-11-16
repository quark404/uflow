"""Run the frozen runtime's expert check without creating or scoring a policy."""

import json
import os
from pathlib import Path
import sys
import traceback

import eval_policy as upstream
from evaluation.simulation.scripts.robotwin2_smoke_driver import local_embodiment


def main():
    original = upstream.eval_function_decorator

    def resolve(policy_name, function_name):
        if policy_name == 'uflow' and function_name == 'get_model':
            return lambda args: None
        return original(policy_name, function_name)

    def evaluate(task_name, task_env, args, model, st_seed, **kwargs):
        seed = int(os.environ['UFLOW_DEBUG_EXPERT_SEED'])
        local_embodiment(args, Path(os.environ['ROBOTWIN_EVAL_RESULT_ROOT']))
        args.update(eval_mode=True, render_freq=0)
        initialized = False
        try:
            task_env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
            initialized = True
            task_env.play_once()
            plan_success = bool(task_env.plan_success)
            task_success = bool(task_env.check_success())
            print('EXPERT_RESULT ' + json.dumps({'task': task_name, 'seed': seed,
                  'plan_success': plan_success, 'check_success': task_success,
                  'expert_valid': plan_success and task_success}), flush=True)
        except Exception as error:
            print('EXPERT_EXCEPTION ' + json.dumps({'task': task_name, 'seed': seed,
                  'type': type(error).__name__, 'error': str(error)}), flush=True)
            traceback.print_exc()
            raise
        finally:
            if initialized:
                task_env.close_env()
        return seed + 1, 0

    upstream.eval_function_decorator = resolve
    upstream.eval_policy = evaluate
    upstream.main(upstream.parse_args_and_config())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
