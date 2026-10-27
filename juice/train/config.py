"""Training configuration: one flat dataclass, loaded from a YAML file.

The YAML files in configs/train/ hold the settings of the paper's runs. Unknown keys
are an error, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from juice.representations import IMAGE_SPACES, TEXT_CANVAS


@dataclass
class TrainConfig:
    run_name: str
    train_manifests: list[str] = field(default_factory=list)
    train_manifest_counts: list[int] = field(default_factory=list)

    # Model and initialization
    image_space: str = "siglip2"         # "siglip2" or "webssl_dino"
    init_from: str | None = None         # model folder (model.safetensors) or a training checkpoint
    output_dir: str = "outputs/train"
    hidden_size: int = 1792
    depth: int = 26
    num_heads: int = 28
    head_dim: int = 64

    # Data
    image_size: int = 224
    text_canvas: int = TEXT_CANVAS
    shuffle_buffer: int = 1000
    num_workers: int = 8                 # data workers per GPU
    prefetch: int = 4
    wds_shard_seed: int = 4242
    dataset_info_path: str = "data/dataset_info.json"
    train_datasets: list[str] = field(default_factory=list)
    train_dataset_samples: list[int] = field(default_factory=list)

    # Objective (juice/train/loss.py)
    task_mixture: list[float] = field(default_factory=lambda: [0.556, 0.222, 0.222])  # joint, t2i, i2t
    t_lognorm_mu: float = 0.0
    t_lognorm_sigma: float = 1.0
    t_shift: float = 8.485               # image time shift: 8.485 SigLIP2, 8.0 WebSSL-DINO
    text_t_mu: float = -1.5
    text_t_sigma: float = 0.8
    text_t_shift: float = 1.0
    noise_scale: float = 1.0             # image noise std
    text_noise_scale: float = 2.0        # text noise std
    token_t_span_prob: float = 0.15
    token_t_indep_prob: float = 0.10
    lambda_img: float = 1.0
    lambda_txt: float = 0.25
    qa_answer_window: int = 12
    qa_window_tail_weight: float = 0.1
    qa_span_regimes: list[str] = field(default_factory=lambda: ["i2t"])
    qa_rows_force_i2t: bool = True
    img_known_inpaint: bool = False
    img_known_regimes: list[str] = field(default_factory=lambda: ["product", "t2i"])

    # Opt-in robotic VLA workflow. Legacy configs remain unchanged.
    action_dim: int = 0
    action_horizon: int = 16
    action_adapter: str = "continuous"
    action_hidden_dim: int = 256
    init_backbone_only: bool = False  # explicitly discard Action weights when migrating layouts
    action_representation: str = "continuous"  # continuous | x_tokenizer (frozen Q(E(A)))
    x_tokenizer_checkpoint: str | None = None
    x_tokenizer_latent_scale: float = 1.0
    x_tokenizer_use_anchor: bool = False
    x_tokenizer_robot_type_id: int = 0  # checkpoint registry: Unknown=0; explicit override per record
    action_native_dim: int | None = None  # padded mode fallback for unlabeled inference records
    action_mode: str = "fixed"
    action_fields: list[str] = field(default_factory=list)
    action_layouts: dict[str, list[str]] = field(default_factory=dict)
    action_noise_scale: float = 1.0
    lambda_action: float = 1.0
    vla_tasks: dict[str, float] = field(default_factory=lambda: {"action_policy": 1.0})

    # Optimization
    seed: int = 4242
    batch_size: int = 4096               # global batch = micro_batch_size * grad_accum_steps * GPUs
    micro_batch_size: int = 8
    grad_accum_steps: int = 64
    num_steps: int = 60_000
    learning_rate: float = 4e-4
    warmup_steps: int = 5000             # linear warmup from 1e-6, then constant
    adam_beta2: float = 0.95
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    ema_decay: float = 0.99995
    ema_fast_decay: float = 0.9996       # the released weights are this EMA
    ddp_bf16_compress: bool = False      # bf16 gradient all-reduce
    compile_model: bool = True

    # Logs and checkpoints
    log_every: int = 50
    ckpt_every: int = 2500               # rolling checkpoints (the last save_keep are kept)
    ckpt_milestones: list[int] = field(default_factory=list)  # kept forever
    save_keep: int = 3

    def __post_init__(self) -> None:
        for name in ("hidden_size", "depth", "num_heads", "head_dim"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % 4:
            raise ValueError("hidden_size must be divisible by 4 for image position embeddings")
        from juice.action_schema import validate_action_mode
        validate_action_mode(self)
        if self.action_representation not in ("continuous", "x_tokenizer"):
            raise ValueError("unknown action_representation")
        if self.action_representation == "x_tokenizer":
            import math
            if self.action_mode != "fixed" or self.action_dim <= 0:
                raise ValueError("frozen X-Tokenizer uses its native fixed layout; do not apply raw schema masks to latents")
            if not self.x_tokenizer_checkpoint or not math.isfinite(self.x_tokenizer_latent_scale) or self.x_tokenizer_latent_scale <= 0:
                raise ValueError("frozen codec needs checkpoint and positive finite latent scale")
            if self.x_tokenizer_robot_type_id < 0:
                raise ValueError("invalid X-Tokenizer robot type ID")
        if self.action_dim < 0 or self.action_horizon <= 0 or self.action_hidden_dim <= 0:
            raise ValueError("invalid action dimensions")
        if self.action_adapter not in ("continuous", "mlp"):
            raise ValueError("action_adapter must be continuous or mlp")
        if self.action_noise_scale <= 0 or self.lambda_action < 0:
            raise ValueError("invalid action objective scales")
        if self.action_dim:
            from juice.train.vla import validate_tasks
            validate_tasks(self.vla_tasks)
            if self.img_known_inpaint:
                raise ValueError("VLA uses vla_known masks instead of legacy image inpainting")
        if self.image_space not in IMAGE_SPACES:
            raise ValueError(f"image_space must be one of {sorted(IMAGE_SPACES)}, got {self.image_space!r}")
        if len(self.train_manifests) != len(self.train_manifest_counts):
            raise ValueError("train_manifests and train_manifest_counts must have the same length")
        if not isinstance(self.train_datasets, list) or not isinstance(self.train_dataset_samples, list):
            raise ValueError("train_datasets and train_dataset_samples must be lists")
        if self.train_datasets:
            if not isinstance(self.dataset_info_path, str) or not self.dataset_info_path:
                raise ValueError("dataset_info_path must be a nonempty path")
            if self.train_manifests or self.train_manifest_counts:
                raise ValueError("use train_datasets or train_manifests, not both")
            if self.action_dim or self.img_known_inpaint:
                raise ValueError("train_datasets supports image-caption Base training, not VLA or inpainting")
            if any(not isinstance(name, str) or not name for name in self.train_datasets):
                raise ValueError("train_datasets must contain nonempty dataset names")
            if len(set(self.train_datasets)) != len(self.train_datasets):
                raise ValueError("train_datasets contains duplicate dataset names")
        if self.train_dataset_samples:
            if len(self.train_dataset_samples) != len(self.train_datasets):
                raise ValueError("train_dataset_samples must match train_datasets")
            if any(not isinstance(count, int) or isinstance(count, bool) or count < 0
                   for count in self.train_dataset_samples):
                raise ValueError("train_dataset_samples must be integers >= 0 (0 means all)")
        if len(self.task_mixture) != 3 or min(self.task_mixture) < 0 or sum(self.task_mixture) <= 0:
            raise ValueError(f"task_mixture must be 3 non-negative weights, got {self.task_mixture}")
        for name in list(self.qa_span_regimes) + list(self.img_known_regimes):
            if name not in ("product", "t2i", "i2t"):
                raise ValueError(f"unknown regime {name!r} (product, t2i, i2t)")
        if self.qa_answer_window <= 0:
            raise ValueError("qa_answer_window must be positive")

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> "TrainConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"{path}: unknown config keys {unknown}")
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)
