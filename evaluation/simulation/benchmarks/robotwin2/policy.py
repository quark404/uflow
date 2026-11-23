"""Evaluate frozen, expert-screened RoboTwin episodes without repeating the expert."""

import json
import os
import sys
from pathlib import Path

import eval_policy as upstream
from evaluation.simulation.benchmarks.robotwin2.camera import (
    SINGLE_TOP, T_MOSAIC, policy_camera_args, selected_camera_metadata,
)
from evaluation.simulation.benchmarks.robotwin2.expert import fix_clutter_bounds
from evaluation.simulation.benchmarks.robotwin2.embodiment import local_embodiment
from evaluation.simulation.benchmarks.robotwin2.success_state import initialize_success_state


def skip_wrist_rgb(camera):
    """Keep wrist cameras in the scene, but omit their image capture and readback."""
    def without_wrist(method):
        def call(*args, **kwargs):
            enabled = camera.collect_wrist_camera
            camera.collect_wrist_camera = False
            try:
                return method(*args, **kwargs)
            finally:
                camera.collect_wrist_camera = enabled
        return call

    camera.update_picture = without_wrist(camera.update_picture)
    camera.get_rgba = without_wrist(camera.get_rgba)


def evaluate(task_name, task_env, args, model, st_seed, *, test_num=100,
             video_size=None, instruction_type=None):
    if args.get('eval_video_log'):
        raise ValueError('prepared seed evaluation does not support video')
    mosaic = getattr(model, "camera_layout", SINGLE_TOP) == T_MOSAIC
    optimize_images = not mosaic and os.environ.get('UFLOW_ROBOTWIN_SKIP_WRIST_RGB') == '1'
    if optimize_images and any(args['data_type'].get(name) for name in
                               ('depth', 'mesh_segmentation', 'actor_segmentation', 'pointcloud')):
        raise ValueError('skip-wrist RGB evaluation does not support additional camera modalities')
    if Path(args['left_robot_file']).resolve() != Path(args['right_robot_file']).resolve():
        raise ValueError('local asset adapter requires one shared dual-arm embodiment')
    local_embodiment(args, Path(os.environ['ROBOTWIN_EVAL_RESULT_ROOT']))
    from envs._base_task import Base_Task
    fix_clutter_bounds(Base_Task)
    episodes = json.loads(os.environ['UFLOW_ROBOTWIN_PREPARED_EPISODES'])
    if len(episodes) != test_num:
        raise ValueError('prepared seed count does not match test count')
    task_env.suc = task_env.test_num = 0
    args['eval_mode'] = True
    policy_args = (policy_camera_args(args, selected_camera_metadata(model.client.metadata, model.unnorm_key))
                   if mosaic else args)
    eval_func = upstream.eval_function_decorator(args['policy_name'], 'eval')
    reset_func = upstream.eval_function_decorator(args['policy_name'], 'reset_model')
    for number, item in enumerate(episodes, 1):
        seed, offset, instruction = item['seed'], item['offset'], item['instruction']
        print(f'[EPISODE_START] episode={number}/{test_num} seed={seed} '
              f'source=cached cache_index={offset} attempt=1/1', flush=True)
        try:
            task_env.setup_demo(now_ep_num=offset, seed=seed, is_test=True, **policy_args)
            if optimize_images:
                skip_wrist_rgb(task_env.cameras)
            initialize_success_state(task_name, task_env)
            task_env.set_instruction(instruction=instruction)
            reset_func(model)
            while task_env.take_action_cnt < task_env.step_lim:
                eval_func(task_env, model, task_env.get_obs())
                if task_env.eval_success:
                    break
            success = bool(task_env.eval_success)
        finally:
            task_env.close_env(clear_cache=(number % args['clear_cache_freq'] == 0))
        task_env.suc += int(success)
        task_env.test_num += 1
        print(f'[EPISODE_DONE] episode={number}/{test_num} seed={seed} '
              f'source=cached cache_index={offset} attempt=1/1 success={int(success)}', flush=True)
    return episodes[-1]['seed'] + 1, task_env.suc


def main():
    upstream.eval_policy = evaluate
    upstream.main(upstream.parse_args_and_config())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
