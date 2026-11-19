"""5090 evaluation defaults; no model or normalization semantics live here."""

from pathlib import Path

# The controller lives under deployment/5090; a frozen worker is top-level.
ROOT = Path(__file__).resolve().parents[3 if __package__.startswith('deployment.') else 1]
DATA = Path('/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data')
SUBMISSIONS = DATA / 'cluster-submissions'
CAMPAIGN = DATA / 'robotwin2-campaigns/cosine15k'
# Stable local destination, independent of a controller's frozen source path.
RESULT_ROOT = Path('/home/users/yaoting.huang-labs/uflow/evaluation/.result/robotwin2/cosine15k')
BASELINE = SUBMISSIONS / 'robotwin2-5090-aidc-resume4-20261116-220130'
FIRST_RETRY = SUBMISSIONS / 'robotwin2-retry50-bcloud-20261117-014146'
REPLACEMENTS = DATA / 'robotwin2-missing-seeds-20261117-132544/replacements.json'
FIXED_SEEDS = DATA / 'robotwin2-campaigns/vl2a-cosine15k-historical1000/historical_prepared_seeds.json'
CHECKPOINT = '/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/robotwin2-cosine15k-20261116-1938/checkpoint_015000.pt'
CHECKPOINT_SHA256 = '4601f22da5bc074809cda7624584c199f18ea933dbbf5245c7b805d807b24c90'
UNNORM_KEY = 'robotwin2_0'
IMPORT_HISTORY = True
MODELS = {
    'cosine15k': dict(checkpoint=CHECKPOINT, checkpoint_sha256=CHECKPOINT_SHA256,
                     directory=CAMPAIGN, result_root=RESULT_ROOT, import_history=True),
    'vl2a-cosine15k': dict(
        checkpoint='/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-training/robotwin2-vl2a-cosine15k-20261117-r2/checkpoint_015000.pt',
        checkpoint_sha256='122657e1db3aac1839c1899616426f1abe3df3bfe9ada985c2fbb7a831b5c8ff',
        directory=DATA / 'robotwin2-campaigns/vl2a-cosine15k-historical1000',
        result_root=RESULT_ROOT.parent / 'vl2a-cosine15k-historical1000',
        cache=FIXED_SEEDS,
        import_history=False),
}


def select_model(name):
    """Select an explicit checkpoint profile before any ledger or submission."""
    global CHECKPOINT, CHECKPOINT_SHA256, IMPORT_HISTORY, UNNORM_KEY
    model = MODELS[name]
    CHECKPOINT, CHECKPOINT_SHA256 = model['checkpoint'], model['checkpoint_sha256']
    IMPORT_HISTORY = model['import_history']
    UNNORM_KEY = 'robotwin2_0'


def select_checkpoint(path):
    """A published bucket path is the identity of a new, immutable checkpoint."""
    global CHECKPOINT, CHECKPOINT_SHA256, IMPORT_HISTORY, UNNORM_KEY
    CHECKPOINT, CHECKPOINT_SHA256, IMPORT_HISTORY = str(path), None, False
    UNNORM_KEY = None


IMAGE = 'docker.hobot.cc/imagesys/starvla-robotwin:20260806'
IMAGE_DIGEST = 'sha256:f58de300dab4a844e9001beaa19ed39d852012188f4b90ca4b312c8606c95207'
IMAGE_ID = 'sha256:b7fc247bce01098be4f0909fffdc6b106d0806e4fbb03b1720723933a60dad3e'
QUEUES = {'project-5090-horizon-labs-aidc': ('hcloud', 10080),
          'project-5090-robot-lab-debug-bcloud-bj': ('bcloud-bj-zone1', 240),
          'project-h20-robot-lab-acloud-langfang': ('acloud-langfang', 10080)}
WORKERS_PER_GPU = 4
WORKERS_BY_QUEUE = {queue: (10 if cluster == 'acloud-langfang' else 4)
                    for queue, (cluster, _) in QUEUES.items()}
BASE_PORT = 17660
TASK_TIMEOUT_SECONDS = 14400
URDF = '/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/robotwin/aloha/arx5_description_isaac.pruned.urdf'
JOB_PREFIX = 'uflow_robotwin2_campaign_'
TERMINAL = {'failed', 'succeeded', 'success', 'stopped', 'cancelled', 'canceled'}
