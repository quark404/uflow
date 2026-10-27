"""Cluster-only, single-node VL smoke: 20 fresh steps and 2 resumed steps."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path


def outside_bucket(path: str | Path) -> Path:
    original = Path(path).expanduser().absolute()
    resolved = original.resolve()
    bucket = Path('/horizon-bucket')
    if original.is_relative_to(bucket) or resolved.is_relative_to(bucket.resolve()):
        raise ValueError(f'Writing under /horizon-bucket is forbidden: {path}')
    return resolved


def cluster_rank(environment: dict, world_size: int = 8) -> int:
    if world_size not in (4, 8):
        raise ValueError('This smoke supports only 4 or 8 ranks on one node.')
    if environment.get('JUICE_CLUSTER_IO_CONFIRMED') != '1':
        raise ValueError('Confirm read-only bucket mounts and disabled bucket output in the cluster platform, '
                         'then set JUICE_CLUSTER_IO_CONFIRMED=1 in the cluster job environment.')
    if not environment.get('WORKING_PATH'):
        raise ValueError('WORKING_PATH must point to the uploaded code on the cluster; do not run locally.')
    if int(environment.get('WORLD_SIZE', '0')) != world_size:
        raise ValueError(f'This smoke requires exactly {world_size} distributed ranks.')
    if int(environment.get('LOCAL_WORLD_SIZE', '0')) != world_size:
        raise ValueError(f'This smoke requires one node with {world_size} local ranks.')
    rank = int(environment.get('RANK', '-1'))
    if not 0 <= rank < world_size or int(environment.get('LOCAL_RANK', '-1')) != rank:
        raise ValueError(f'Expected RANK == LOCAL_RANK in [0, {world_size - 1}] on one node.')
    return rank


def prepare_environment(output_root: Path) -> None:
    sys.dont_write_bytecode = True
    cache_root = outside_bucket(output_root / '.cache')
    caches = {
        'HF_HOME': 'huggingface', 'HF_HUB_CACHE': 'huggingface/hub',
        'HF_ASSETS_CACHE': 'huggingface/assets', 'HF_DATASETS_CACHE': 'huggingface/datasets',
        'TRANSFORMERS_CACHE': 'huggingface/hub', 'XDG_CACHE_HOME': 'xdg',
        'TORCH_HOME': 'torch', 'TORCHINDUCTOR_CACHE_DIR': 'torchinductor',
        'TRITON_CACHE_DIR': 'triton', 'CUDA_CACHE_PATH': 'cuda',
    }
    for name, folder in caches.items():
        destination = outside_bucket(cache_root / folder)
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(destination)
    outside_bucket('/tmp')
    os.environ['TMPDIR'] = '/tmp'
    tempfile.tempdir = '/tmp'
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      PYTHONDONTWRITEBYTECODE='1')
    model_root = Path('/horizon-bucket/robot_lab/users/yaoting.huang-labs')
    for name, folder in {'JUICE_T5_DIR': 'flan-t5-small',
                         'JUICE_SIGLIP2_DIR': 'siglip2-so400m-patch14-224'}.items():
        os.environ.setdefault(name, str(model_root / folder))
        if not Path(os.environ[name]).is_dir():
            raise FileNotFoundError(f'{name} is not a readable model directory: {os.environ[name]}')


def check_log(path: Path, world_size: int = 8) -> dict:
    with path.open(encoding='utf-8') as source:
        records = [json.loads(line) for line in source if line.strip()]
    if [record['step'] for record in records] != list(range(1, 23)):
        raise RuntimeError('Expected exactly steps 1..22, including resumed steps 21 and 22.')
    for record in records:
        for key in ('loss', 'loss_img', 'loss_txt', 'grad_norm'):
            if not math.isfinite(record[key]):
                raise RuntimeError(f'Nonfinite {key} at step {record["step"]}')
        for key in ('rows_joint', 'rows_t2i', 'rows_i2t'):
            if record[key] <= 0:
                raise RuntimeError(f'Missing objective {key} at step {record["step"]}')
    return {'status': 'PASS', 'fresh_steps': 20, 'resumed_steps': 2,
            'final_loss': records[-1]['loss'], 'world_size': world_size}


def train_and_resume(cfg, run_dir: Path, rank: int) -> None:
    import torch
    from juice.train.trainer import train

    torch.distributed.init_process_group('nccl')
    try:
        if rank == 0:
            print(json.dumps({'smoke_phase': 'fresh_training_started'}), flush=True)
        train(cfg, max_steps=20)
        checkpoint = outside_bucket(run_dir / 'checkpoints/checkpoint_000020.pt')
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Missing step-20 checkpoint: {checkpoint}')
        if rank == 0:
            print(json.dumps({'smoke_phase': 'checkpoint_20_saved', 'path': str(checkpoint),
                              'bytes': checkpoint.stat().st_size}), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.distributed.barrier()
        if rank == 0:
            print(json.dumps({'smoke_phase': 'resumed_training_started'}), flush=True)
        train(cfg, resume=str(checkpoint), max_steps=2)
        if rank == 0:
            print(json.dumps({'smoke_phase': 'resumed_training_completed'}), flush=True)
    finally:
        torch.distributed.destroy_process_group()


def smoke_config_path(world_size: int, profile: str) -> Path:
    if world_size not in (4, 8) or profile not in ('full', 'small'):
        raise ValueError('Expected full/small profile and 4/8 ranks.')
    if profile == 'small' and world_size != 8:
        raise ValueError('The small smoke profile is configured only for 8 ranks.')
    prefix = 'base_vl_smoke_small' if profile == 'small' else 'base_vl_smoke'
    return Path('configs/base') / f'{prefix}_{world_size}gpu.yaml'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world-size', type=int, choices=(4, 8), default=8)
    parser.add_argument('--profile', choices=('full', 'small'), default='full')
    parser.add_argument('--run-name')
    parser.add_argument('--output-dir', default='/job_data/juice_smoke')
    parser.add_argument('--local-rank', '--local_rank', type=int)
    args = parser.parse_args()
    rank = cluster_rank(os.environ, args.world_size)
    config_path = smoke_config_path(args.world_size, args.profile)
    args.run_name = args.run_name or config_path.stem
    code_root = Path(__file__).resolve().parents[1]
    if Path(os.environ['WORKING_PATH']).resolve() != code_root:
        raise ValueError('WORKING_PATH must be the uploaded JUICE repository root.')
    if not args.run_name or args.run_name in ('.', '..') or Path(args.run_name).name != args.run_name:
        raise ValueError('--run-name must be a single directory name.')
    output_root = outside_bucket(args.output_dir)
    run_dir = outside_bucket(output_root / args.run_name)
    if run_dir.exists():
        raise FileExistsError(f'Refusing to overwrite an earlier run: {run_dir}; choose another --run-name.')
    prepare_environment(output_root)
    os.chdir(code_root)
    sys.path.insert(0, str(code_root))

    import torch
    from juice.train.config import TrainConfig
    from juice.train.trainer import build_model

    cfg = TrainConfig.from_yaml(code_root / config_path,
                               run_name=args.run_name, output_dir=str(output_root))
    if cfg.action_dim or cfg.init_from or cfg.num_steps != 22:
        raise ValueError('Expected a fresh VL-only backbone and 22 total smoke steps.')
    if cfg.batch_size != cfg.micro_batch_size * cfg.grad_accum_steps * args.world_size:
        raise ValueError(f'Global batch does not match the {args.world_size}-GPU topology.')
    if not torch.cuda.is_available() or torch.cuda.device_count() != args.world_size:
        raise RuntimeError(f'The cluster container must expose exactly {args.world_size} CUDA GPUs.')
    torch.cuda.set_device(rank)
    with torch.device('meta'):
        skeleton = build_model(cfg)
    parameter_count = sum(parameter.numel() for parameter in skeleton.parameters())
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in skeleton.parameters())
    del skeleton
    minimum_gpu_bytes = parameter_bytes * 6
    free_bytes, total_bytes = torch.cuda.mem_get_info(rank)
    architecture = {name: getattr(cfg, name) for name in ('hidden_size', 'depth', 'num_heads', 'head_dim')}
    print(json.dumps({'rank': rank, 'gpu': torch.cuda.get_device_name(rank), 'torch': torch.__version__,
                      'profile': args.profile, 'architecture': architecture, 'parameter_count': parameter_count,
                      'free_gib': round(free_bytes / 2**30, 2), 'total_gib': round(total_bytes / 2**30, 2),
                      'output_dir': str(output_root), 'tmpdir': os.environ['TMPDIR'],
                      'model_grad_adam_two_ema_minimum_gib': round(minimum_gpu_bytes / 2**30, 2)}), flush=True)
    if free_bytes <= minimum_gpu_bytes:
        raise RuntimeError('Configured DDP weights, gradients, Adam states and two EMA copies already exceed '
                           'available GPU memory, before encoders, activations or DDP buffers. '
                           'Use larger-memory cluster GPUs or implement model/optimizer sharding; '
                           'this smoke does not silently shrink the backbone.')
    required_disk_bytes = parameter_bytes * 10 + 5 * 2**30
    if shutil.disk_usage(output_root).free < required_disk_bytes:
        raise RuntimeError(f'Need at least {required_disk_bytes / 2**30:.1f} GiB free for two full checkpoints.')
    for env_name in ('JUICE_T5_DIR', 'JUICE_SIGLIP2_DIR'):
        if not (Path(os.environ[env_name]) / 'config.json').is_file():
            raise FileNotFoundError(f'{env_name} has no config.json')

    train_and_resume(cfg, run_dir, rank)
    if rank == 0:
        final_checkpoint = outside_bucket(run_dir / 'checkpoints/checkpoint_000022.pt')
        if not final_checkpoint.is_file():
            raise FileNotFoundError(f'Missing resumed checkpoint: {final_checkpoint}')
        report = check_log(run_dir / 'log.jsonl', args.world_size)
        report.update(profile=args.profile, architecture=architecture, parameter_count=parameter_count)
        (run_dir / 'smoke_result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
