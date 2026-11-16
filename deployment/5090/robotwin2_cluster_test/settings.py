"""AIDC 5090 RoboTwin evaluation configuration."""

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[3]
QUEUE = 'project-5090-horizon-labs-aidc'
CLUSTER = 'hcloud'
GPU_COUNT = 8
WORKERS_PER_GPU = 4
BASE_PORT = 17660
IMAGE = 'docker.hobot.cc/imagesys/starvla-robotwin:20260806'
IMAGE_DIGEST = 'sha256:f58de300dab4a844e9001beaa19ed39d852012188f4b90ca4b312c8606c95207'
HWM_COMMON = Path('/home/users/yaoting.huang-labs/hwm/examples/simBenchmarks/Robotwin/eval_horizon/common')
IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc', '.result', '.git', '*.local.json')
