"""Screen candidate scenes with the RoboTwin expert, without loading a policy."""

import json
import os
import random
import sys
from pathlib import Path

import eval_policy as upstream
from envs.utils.create_actor import UnStableError

from evaluation.simulation.benchmarks.robotwin2.seeds import SeedJournal, screen
from evaluation.simulation.benchmarks.robotwin2.environment import local_embodiment


def fix_clutter_bounds(base_task):
    """Apply RoboTwin 3ada624 bounds semantics to the old installed runtime."""
    original = base_task.get_cluttered_table
    expected = (10, [-0.59, 0.59], [-0.34, 0.34], [0.741])
    if original.__defaults__ != expected:
        raise RuntimeError('unrecognized or already mutated RoboTwin clutter defaults')

    def fixed(self, cluttered_numbers=10, xlim=None, ylim=None, zlim=None):
        return original(self, cluttered_numbers,
                        list(expected[1] if xlim is None else xlim),
                        list(expected[2] if ylim is None else ylim),
                        list(expected[3] if zlim is None else zlim))

    base_task.get_cluttered_table = fixed


def instruction_for_seed(generate, task_name, info, target, split, seed):
    state = random.getstate()
    try:
        random.seed(f'{seed}:0')
        results = generate(task_name, [info['info']], target)
    finally:
        random.setstate(state)
    candidates = results[0][split]
    if not candidates:
        raise RuntimeError('no generated instruction for requested split')
    return random.Random(f'{seed}:select').choice(candidates)


def screen_task(task_name, task_env, args, model, st_seed, *, test_num=100,
                video_size=None, instruction_type=None):
    contract = json.loads(os.environ['UFLOW_ROBOTWIN_SCREEN_CONTRACT'])
    if (contract['task'] != task_name or contract['mode'] != args['task_config']
            or 100000 * (1 + contract['run_seed']) != st_seed or contract['target'] != test_num
            or contract['instruction_type'] != instruction_type):
        raise ValueError('screening contract does not match simulator arguments')
    if Path(args['left_robot_file']).resolve() != Path(args['right_robot_file']).resolve():
        raise ValueError('local asset adapter requires one shared dual-arm embodiment')
    local_embodiment(args, Path(os.environ['ROBOTWIN_EVAL_RESULT_ROOT']))
    from envs._base_task import Base_Task
    fix_clutter_bounds(Base_Task)
    args['eval_mode'] = True
    original_render = args['render_freq']
    task_env.test_num = task_env.suc = 0

    def setup(seed, render, episode):
        args['render_freq'] = render
        task_env.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **args)

    def cleanup():
        # A cleanup failure is not proof of an invalid seed; abort rather than hide it.
        task_env.close_env(clear_cache=True)

    def assess(seed):
        episode = sum(row['status'] == 'valid' for row in journal.rows())
        try:
            setup(seed, 0, episode)
        except UnStableError as error:
            cleanup()
            return 'rejected_expert', f'UnStableError: {error}'
        try:
            try:
                info = task_env.play_once()
            except UnStableError as error:
                return 'rejected_expert', f'UnStableError: {error}'
            except IndexError as error:
                # The upstream expert can index an empty grasp action after its
                # planner has already failed. This candidate cannot pass the
                # official plan_success check; unrelated IndexErrors still stop.
                if task_env.plan_success:
                    raise
                return 'rejected_expert', f'plan_failed; IndexError: {error}'
            except AssertionError as error:
                # The old RoboTwin runtime asserts when no grasp pose exists.
                # Restrict rejection to that exact upstream assertion.
                traceback = error.__traceback__
                while traceback.tb_next is not None:
                    traceback = traceback.tb_next
                code = traceback.tb_frame.f_code
                if (str(error) != 'target_pose cannot be None for move action.'
                        or code.co_name != '__init__'
                        or not Path(code.co_filename).as_posix().endswith('/envs/utils/action.py')):
                    raise
                return 'rejected_expert', f'unreachable_grasp; AssertionError: {error}'
            if not (task_env.plan_success and task_env.check_success()):
                return 'rejected_expert', 'expert_check'
        finally:
            cleanup()
        try:
            setup(seed, original_render, episode)
        except UnStableError as error:
            cleanup()
            return 'rejected_setup', f'UnStableError: {error}'
        try:
            instruction = instruction_for_seed(upstream.generate_episode_descriptions, task_name,
                                               info, test_num, instruction_type, seed)
        finally:
            cleanup()
        return 'valid', instruction

    with SeedJournal(os.environ['UFLOW_ROBOTWIN_SCREEN_JOURNAL'], contract) as journal:
        rows = screen(journal, assess, max_candidates=int(os.environ['UFLOW_ROBOTWIN_MAX_CANDIDATES']))
    print('[SEED_SCREEN_DONE] ' + json.dumps({'task': task_name, 'mode': args['task_config'],
          'accepted': sum(row['status'] == 'valid' for row in rows), 'checked': len(rows)}), flush=True)
    return rows[-1]['seed'] + 1, 0


def main():
    original = upstream.eval_function_decorator

    def resolve(policy_name, function_name):
        if policy_name == 'uflow' and function_name == 'get_model':
            return lambda args: None
        return original(policy_name, function_name)

    upstream.eval_function_decorator = resolve
    upstream.eval_policy = screen_task
    upstream.main(upstream.parse_args_and_config())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
