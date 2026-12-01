"""Training configuration: one flat dataclass, loaded from a YAML file.

Configs select current mixed training or optional compatibility workflows.
Unknown keys are an error, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Literal

import yaml

from juice.model.representations import IMAGE_SPACES, TEXT_CANVAS
from juice.utils.mosaic import MOSAIC_SIZE, SINGLE_TOP, T_MOSAIC, camera_contract


_RETIRED_TRAIN_OPTIONS = frozenset({"ema_cache_parameters", "compile_vision_encoder", "mixed_defer_metrics"})


class YamlConfig:
    """Strict YAML loading and serialization shared by training configurations."""

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides):
        return cls.from_document(yaml.safe_load(Path(path).read_text(encoding="utf-8")), path, **overrides)

    @classmethod
    def from_document(cls, raw, path, **overrides):
        if raw is None:
            raw = {}
        if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
            raise ValueError(f"{path}: expected a YAML mapping with string keys")
        raw = {**raw, **overrides}
        unknown = sorted(set(raw) - {item.name for item in fields(cls)})
        if unknown:
            raise ValueError(f"{path}: unknown config keys {unknown}")
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainConfig(YamlConfig):
    run_name: str
    train_manifests: list[str] = field(default_factory=list)
    train_manifest_counts: list[int] = field(default_factory=list)

    # Model and initialization
    image_space: str = "siglip2"         # "siglip2" or "webssl_dino"
    init_from: str | None = None         # model folder (model.safetensors) or a training checkpoint
    posttrain_from: str | None = None    # full checkpoint; initialize all model weights from raw "model"
    output_dir: str = "outputs/train"
    hidden_size: int = 1792
    depth: int = 26
    num_heads: int = 28
    head_dim: int = 64

    # Data
    image_size: int = 224
    camera_layout: str = SINGLE_TOP
    cameras: tuple[str, ...] | None = None
    source_camera_layouts: dict[str, str] = field(default_factory=dict)
    text_canvas: int = TEXT_CANVAS
    shuffle_buffer: int = 1000
    num_workers: int = 8                 # data workers per GPU
    prefetch: int = 8
    wds_shard_seed: int = 4242
    dataset_info_path: str = "data/vqa/datasets.json"
    train_datasets: list[str] = field(default_factory=list)
    train_dataset_samples: list[int] = field(default_factory=list)
    profile_steps: int = 0
    data_profile_every: int = 0
    profile_image_io: bool = False
    trajectory_image_read_mode: str = "parallel"
    trajectory_io_threads: int = 8
    trajectory_worker_sharing_strategy: Literal["default", "file_system"] = "file_system"
    trajectory_persistent_workers: bool = True
    trajectory_nofile_soft_limit: int = 65536
    trajectory_task_cache_dir: str | None = None
    trajectory_val_task_cache_dir: str | None = None
    trajectory_source_weights: dict[str, float] = field(default_factory=dict)
    trajectory_color_jitter: dict[str, float] | None = None

    # Objective (juice/training/objectives/loss.py)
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
    flow_time_weight_max: float | None = None
    qa_answer_window: int = 12
    qa_window_tail_weight: float = 0.1
    qa_span_regimes: list[str] = field(default_factory=lambda: ["i2t"])
    qa_rows_force_i2t: bool = True
    language_protocol: str = "pre"
    img_known_inpaint: bool = False
    img_known_regimes: list[str] = field(default_factory=lambda: ["product", "t2i"])

    # Opt-in robotic VLA workflow. Legacy configs remain unchanged.
    action_dim: int = 0
    state_dim: int = 0
    eef8_diagnostics: str = "off"
    eef8_diagnostics_detailed: bool = False
    action_horizon: int = 16
    trajectory_config: str | None = None
    data_preparation_threads: int = 4
    data_preparation_ranks: int | None = None
    data_preparation_readahead: bool = True
    mixed_training: bool = False
    trajectory_only_training: bool = False
    image_text_only_training: bool = False
    mixed_worker_tokenize: bool | None = None
    mixed_worker_prepare: bool | None = None
    mixed_non_blocking: bool = False
    mixed_pin_memory: bool = False
    mixed_copy_stream: bool = False
    mixed_merge_vision: bool = False
    mixed_merge_text: bool = False
    mixed_prepare_tasks: bool = False
    mixed_compact_features: bool | None = None
    vqa_compact_index: bool = False
    mixed_streaming_image_text: bool = False
    image_text_dedup_index: str | None = None
    mixed_domain_cycle: list[str] = field(default_factory=lambda: ["vqa", "trajectory"])
    vqa_source_weights: list[float] = field(default_factory=list)
    action_adapter: str = "continuous"
    action_hidden_dim: int = 256
    num_objectives: int | None = None  # preserve a pretrained objective table when selecting fewer tasks
    use_objective_embedding: bool = False
    init_backbone_only: bool = False  # explicitly discard Action weights when migrating layouts
    action_representation: str = "continuous"
    action_native_dim: int | None = None  # padded mode fallback for unlabeled inference records
    action_mode: str = "fixed"
    action_padding_mask_mode: Literal["none", "eef8_slot_mask"] = "none"
    action_normalization: str = "bounded"
    action_fields: list[str] = field(default_factory=list)
    action_layouts: dict[str, list[str]] = field(default_factory=dict)
    action_noise_scale: float = 1.0
    action_t_mu: float = 0.0
    action_t_sigma: float = 1.0
    action_t_shift: float = 1.0
    action_time_distribution: str = "logit_normal"
    action_flow_time_floor: float = 0.05
    action_prediction_target: Literal["x", "v"] = "x"
    state_dropout_prob: float = 0.0
    lambda_action: float = 1.0
    vla_tasks: dict[str, float] = field(default_factory=lambda: {"action_policy": 1.0})

    # Optimization
    seed: int = 4242
    batch_size: int = 4096               # global batch = micro_batch_size * grad_accum_steps * GPUs
    micro_batch_size: int = 8
    grad_accum_steps: int = 64
    num_steps: int = 60_000
    learning_rate: float = 4e-4
    warmup_steps: int = 5000
    lr_schedule: str = "constant"
    min_learning_rate: float = 1e-6
    adam_beta2: float = 0.95
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    ema_decay: float = 0.99995
    ema_fast_decay: float = 0.9996       # the released weights are this EMA
    profile_tail: bool = False
    profile_trace_steps: int = 0
    gc_after_first_step: str = "off"
    profile_gc_objects: bool = False
    ddp_bf16_compress: bool = False      # bf16 gradient all-reduce
    compile_model: bool = True
    trajectory_checkpoint_every: int = 0
    ddp_gradient_as_bucket_view: bool = False
    ddp_bucket_cap_mb: float | None = None
    mmrit_sdpa_backend: str = "auto"

    # Logs and checkpoints
    log_every: int = 50
    console_every: int = 1
    tensorboard: bool = True
    tensorboard_dir: str | None = None
    ckpt_every: int = 2500               # rolling checkpoints (the last save_keep are kept)
    ckpt_milestones: list[int] = field(default_factory=list)  # kept forever
    save_keep: int = 3
    save_checkpoints: bool = True
    max_runtime_seconds: float | None = None
    checkpoint_reserve_seconds: float = 300.0
    validation_every: int = 0
    validation_vqa_samples: int = 1000
    validation_trajectory_episodes: int = 100
    validation_seed: int | None = None

    @classmethod
    def from_document(cls, raw, path, **overrides):
        if isinstance(raw, dict):
            retired = _RETIRED_TRAIN_OPTIONS.intersection(raw)
            if retired:
                if any(raw[key] is not False for key in retired):
                    warnings.warn(f"{path}: ignoring retired training options {sorted(retired)}",
                                  UserWarning, stacklevel=2)
                raw = {key: value for key, value in raw.items() if key not in retired}
        return super().from_document(raw, path, **overrides)

    def __post_init__(self) -> None:
        if self.posttrain_from and (self.init_from or self.init_backbone_only):
            raise ValueError("posttrain_from cannot be combined with init_from or init_backbone_only")
        if self.num_objectives is not None and (type(self.num_objectives) is not int or self.num_objectives < 12):
            raise ValueError("num_objectives must be an integer of at least 12")
        if self.mixed_worker_tokenize is None:
            self.mixed_worker_tokenize = self.mixed_training
        if self.mixed_compact_features is None:
            self.mixed_compact_features = self.mixed_training
        if self.mixed_worker_prepare is None:
            self.mixed_worker_prepare = (
                self.mixed_training and self.mixed_worker_tokenize and self.mixed_compact_features
            )
        if (self.lr_schedule not in ("constant", "cosine")
                or (self.lr_schedule == "cosine" and (
                    type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.num_steps
                    or not math.isfinite(self.learning_rate) or not math.isfinite(self.min_learning_rate)
                    or not 0 <= self.min_learning_rate <= self.learning_rate))):
            raise ValueError("cosine learning rate requires 0 <= warmup_steps < num_steps and 0 <= min_learning_rate <= learning_rate")
        if (self.mmrit_sdpa_backend not in ("auto", "cudnn")
                or (self.ddp_bucket_cap_mb is not None and (
                    isinstance(self.ddp_bucket_cap_mb, bool)
                    or not isinstance(self.ddp_bucket_cap_mb, (int, float))
                    or not math.isfinite(self.ddp_bucket_cap_mb) or self.ddp_bucket_cap_mb <= 0))):
            raise ValueError("mmrit_sdpa_backend must be auto or cudnn and ddp_bucket_cap_mb must be positive or null")
        if self.language_protocol not in ("pre", "separate_v1"):
            raise ValueError("language_protocol must be pre or separate_v1")
        if (self.flow_time_weight_max is not None
                and (isinstance(self.flow_time_weight_max, bool)
                     or not isinstance(self.flow_time_weight_max, (int, float))
                     or not math.isfinite(self.flow_time_weight_max) or self.flow_time_weight_max <= 0)):
            raise ValueError("flow_time_weight_max must be positive and finite or null")
        if self.action_time_distribution not in ("logit_normal", "beta_noise"):
            raise ValueError("action_time_distribution must be logit_normal or beta_noise")
        if (isinstance(self.action_flow_time_floor, bool)
                or not isinstance(self.action_flow_time_floor, (int, float))
                or not 0 < self.action_flow_time_floor <= 1):
            raise ValueError("action_flow_time_floor must be in (0, 1]")
        if self.action_prediction_target not in ("x", "v"):
            raise ValueError("action_prediction_target must be x or v")
        if (isinstance(self.state_dropout_prob, bool)
                or not isinstance(self.state_dropout_prob, (int, float))
                or not math.isfinite(self.state_dropout_prob) or not 0 <= self.state_dropout_prob <= 1):
            raise ValueError("state_dropout_prob must be between 0 and 1")
        if type(self.use_objective_embedding) is not bool or (self.use_objective_embedding and not self.action_dim):
            raise ValueError("use_objective_embedding requires an action-enabled model")
        if self.gc_after_first_step not in ("off", "collect", "freeze"):
            raise ValueError("gc_after_first_step must be off, collect or freeze")
        if self.trajectory_image_read_mode not in ("parallel", "serial", "batched"):
            raise ValueError("trajectory_image_read_mode must be parallel, serial or batched")
        if self.trajectory_image_read_mode != "parallel" and not self.mixed_training:
            raise ValueError("trajectory_image_read_mode experiments require mixed_training")
        if self.trajectory_worker_sharing_strategy not in ("default", "file_system"):
            raise ValueError("trajectory_worker_sharing_strategy must be default or file_system")
        if type(self.trajectory_persistent_workers) is not bool:
            raise ValueError("trajectory_persistent_workers must be boolean")
        for name, minimum in (("num_workers", 0), ("prefetch", 1), ("trajectory_nofile_soft_limit", 0),
                              ("trajectory_io_threads", 0)):
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.trajectory_task_cache_dir is not None:
            if (not isinstance(self.trajectory_task_cache_dir, str)
                    or not Path(self.trajectory_task_cache_dir).is_absolute()
                    or not self.trajectory_config):
                raise ValueError("trajectory_task_cache_dir requires an absolute path and trajectory_config")
        if self.trajectory_val_task_cache_dir is not None and (
                not isinstance(self.trajectory_val_task_cache_dir, str)
                or not Path(self.trajectory_val_task_cache_dir).is_absolute()
                or not self.trajectory_config):
            raise ValueError("trajectory_val_task_cache_dir requires an absolute path and published validation")
        for name in ("mixed_worker_tokenize", "mixed_worker_prepare", "mixed_non_blocking", "mixed_pin_memory",
                     "mixed_copy_stream", "mixed_merge_vision",
                     "mixed_merge_text", "mixed_prepare_tasks", "mixed_compact_features",
                     "vqa_compact_index",
                     "mixed_streaming_image_text"):
            value = getattr(self, name)
            if type(value) is not bool or (value and not self.mixed_training):
                raise ValueError(f"{name} requires boolean opt-in mixed_training")
        if self.mixed_copy_stream and not (self.mixed_pin_memory and self.mixed_non_blocking):
            raise ValueError("mixed_copy_stream requires mixed_pin_memory and mixed_non_blocking")
        if self.mixed_worker_prepare and not (self.mixed_worker_tokenize and self.mixed_compact_features):
            raise ValueError("mixed_worker_prepare requires worker tokenization and compact features")
        if self.mixed_streaming_image_text:
            if self.vqa_compact_index or any(self.train_dataset_samples):
                raise ValueError("streaming image-text requires unlimited sources without compact indexing")
            if not self.image_text_only_training and any(self.vla_tasks.get(name, 0) <= 0 for name in
                   ("caption_joint", "caption_t2i", "caption_i2t")):
                raise ValueError("streaming image-text requires all three caption objectives")
        for name in ("tensorboard", "data_preparation_readahead", "save_checkpoints"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.tensorboard_dir is not None and (
                not isinstance(self.tensorboard_dir, str) or not self.tensorboard_dir.strip()):
            raise ValueError("tensorboard_dir must be a nonempty directory or null")
        for name in ("batch_size", "micro_batch_size", "grad_accum_steps", "num_steps",
                     "validation_vqa_samples"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (type(self.validation_trajectory_episodes) is not int or self.validation_trajectory_episodes < 0
                or (self.validation_trajectory_episodes == 0 and not self.train_only_without_validation)):
            raise ValueError("validation_trajectory_episodes must be positive except for explicit train-only runs")
        for name in ("log_every", "console_every", "ckpt_every", "save_keep",
                     "hidden_size", "depth", "num_heads", "head_dim"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("validation_every", "trajectory_checkpoint_every"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        self._validate_diagnostics()
        if self.validation_seed is not None and (type(self.validation_seed) is not int or self.validation_seed < 0):
            raise ValueError("validation_seed must be a nonnegative integer or null")
        if self.validation_every and not self.mixed_training:
            raise ValueError("held-out validation currently requires mixed_training")
        for name in ("t_lognorm_mu", "text_t_mu", "action_t_mu", "t_lognorm_sigma", "text_t_sigma",
                     "action_t_sigma", "t_shift", "text_t_shift", "action_t_shift", "noise_scale",
                     "text_noise_scale", "action_noise_scale", "lambda_img", "lambda_txt", "lambda_action"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if name.endswith(("sigma", "shift", "noise_scale")) or name.startswith("lambda_"):
                minimum_inclusive = name.endswith("sigma") or name.startswith("lambda_")
                if value < 0 or (not minimum_inclusive and value == 0):
                    raise ValueError(f"invalid objective parameter {name}: {value}")
        if type(self.data_preparation_threads) is not int or not 1 <= self.data_preparation_threads <= 16:
            raise ValueError("data_preparation_threads must be between 1 and 16")
        if self.data_preparation_ranks is not None:
            if type(self.data_preparation_ranks) is not int or self.data_preparation_ranks <= 0:
                raise ValueError("data_preparation_ranks must be a positive integer or null")
        if not math.isfinite(self.checkpoint_reserve_seconds) or self.checkpoint_reserve_seconds < 0:
            raise ValueError("checkpoint_reserve_seconds must be finite and nonnegative")
        if self.max_runtime_seconds is not None:
            if not math.isfinite(self.max_runtime_seconds) or self.max_runtime_seconds <= self.checkpoint_reserve_seconds:
                raise ValueError("max_runtime_seconds must be finite and exceed checkpoint_reserve_seconds")
        if self.hidden_size % 4:
            raise ValueError("hidden_size must be divisible by 4 for image position embeddings")
        from juice.model.action import validate_action_padding_mask_mode
        from juice.model.action_schema import validate_action_mode

        validate_action_mode(self)
        validate_action_padding_mask_mode(self.action_padding_mask_mode, self)
        if type(self.state_dim) is not int or self.state_dim < 0 or (self.state_dim and not self.action_dim):
            raise ValueError("state_dim must be nonnegative and requires an action-enabled model")
        if self.action_representation != "continuous":
            raise ValueError("unknown action_representation")
        if self.action_dim < 0 or self.action_horizon <= 0 or self.action_hidden_dim <= 0:
            raise ValueError("invalid action dimensions")
        if self.trajectory_config is not None:
            if not isinstance(self.trajectory_config, str) or not self.trajectory_config:
                raise ValueError("trajectory_config must be a nonempty config path")
            if not self.action_dim or self.action_mode not in ("fixed", "padded") or self.action_representation != "continuous":
                raise ValueError("raw trajectory tasks require fixed or padded continuous actions")
            if self.train_manifests or self.train_manifest_counts or (self.train_datasets and not self.mixed_training):
                raise ValueError("trajectory_config cannot be mixed with feature manifests or VQA datasets")
        self.camera_layout, self.cameras = camera_contract(self.camera_layout, self.cameras)
        if not isinstance(self.source_camera_layouts, dict) or any(
                not isinstance(name, str) or not name for name in self.source_camera_layouts):
            raise ValueError("source_camera_layouts must map source names to camera layouts")
        for layout in self.source_camera_layouts.values():
            camera_contract(layout)
        if T_MOSAIC in (self.camera_layout, *self.source_camera_layouts.values()) and (
                not self.trajectory_config or self.image_space != "siglip2" or self.image_size != MOSAIC_SIZE):
            raise ValueError("t_mosaic_3view requires trajectory_config and 224px SigLIP2")
        if (not isinstance(self.trajectory_source_weights, dict)
                or (self.trajectory_source_weights and not self.trajectory_config)
                or any(not isinstance(name, str) or not name
                       or type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0
                       for name, weight in self.trajectory_source_weights.items())
                or (self.trajectory_source_weights
                    and not any(self.trajectory_source_weights.values()))):
            raise ValueError("trajectory_source_weights requires trajectory_config, finite nonnegative weights "
                             "by source, and positive total weight")
        if self.trajectory_color_jitter is not None:
            defaults = {"prob": 0.8, "brightness": 0.3, "contrast": 0.3, "saturation": 0.3, "hue": 0.05}
            jitter = self.trajectory_color_jitter
            if not isinstance(jitter, dict) or jitter.keys() - defaults.keys():
                raise ValueError("trajectory_color_jitter must map prob, brightness, contrast, saturation or hue")
            jitter = defaults | jitter
            for name, value in jitter.items():
                maximum = {"prob": 1.0, "hue": 0.5}.get(name, math.inf)
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
                    raise ValueError(f"trajectory_color_jitter.{name} must be finite and in [0, {maximum:g}]")
            if not self.trajectory_config:
                raise ValueError("trajectory_color_jitter requires trajectory_config")
            self.trajectory_color_jitter = jitter
        if type(self.trajectory_only_training) is not bool or (self.trajectory_only_training and not self.mixed_training):
            raise ValueError("trajectory_only_training requires mixed_training")
        if (type(self.image_text_only_training) is not bool
                or (self.image_text_only_training and (
                    not self.mixed_training or self.trajectory_only_training or self.trajectory_config
                    or not self.mixed_streaming_image_text or self.language_protocol != "pre"
                    or not self.action_dim))):
            raise ValueError("image_text_only_training requires streaming pre-language mixed training with an action model and no trajectory")
        if (self.eef8_diagnostics not in ("off", "action", "action_state")
                or (self.eef8_diagnostics != "off"
                    and (not self.mixed_training or self.image_text_only_training or self.action_dim != 16
                         or self.action_mode != "padded" or self.action_representation != "continuous"))
                or (self.eef8_diagnostics == "action_state" and self.state_dim != 16)):
            raise ValueError("EEF8 diagnostics require trajectory training with padded EEF8 actions and matching EEF8 state")
        if (type(self.eef8_diagnostics_detailed) is not bool
                or (self.eef8_diagnostics_detailed and self.eef8_diagnostics == "off")):
            raise ValueError("eef8_diagnostics_detailed requires boolean opt-in and enabled EEF8 diagnostics")
        if self.mixed_training:
            if (not self.trajectory_config and not self.image_text_only_training) or self.action_mode != "padded":
                raise ValueError("mixed_training requires trajectory_config, train_datasets and padded actions")
            if self.trajectory_only_training:
                if (self.train_datasets or self.train_dataset_samples or self.vqa_source_weights
                        or self.mixed_streaming_image_text or self.vqa_compact_index
                        or any(name in self.vla_tasks for name in
                               ("vqa_answer", "caption_joint", "caption_t2i", "caption_i2t"))):
                    raise ValueError("trajectory_only_training cannot include image-text sources or objectives")
            elif self.image_text_only_training:
                if (not self.train_datasets or self.vla_tasks.get("vqa_answer", 0) <= 0
                        or set(self.vla_tasks) - {"vqa_answer", "caption_joint", "caption_t2i", "caption_i2t"}):
                    raise ValueError("image_text_only_training requires image-text objectives and vqa_answer")
            elif not self.train_datasets or self.vla_tasks.get("vqa_answer", 0) <= 0 or not any(
                    weight > 0 for name, weight in self.vla_tasks.items() if name != "vqa_answer"):
                raise ValueError("mixed_training requires vqa_answer and positive trajectory task weights")
            if (not isinstance(self.mixed_domain_cycle, list) or not self.mixed_domain_cycle
                    or any(domain not in ("vqa", "trajectory") for domain in self.mixed_domain_cycle)
                    or set(self.mixed_domain_cycle) != ({"trajectory"} if self.trajectory_only_training
                                                        else {"vqa"} if self.image_text_only_training
                                                        else {"vqa", "trajectory"})
                    or self.grad_accum_steps % len(self.mixed_domain_cycle)):
                raise ValueError("mixed_domain_cycle must match selected domains and divide grad_accum_steps")
        elif self.vqa_source_weights or (self.trajectory_config and self.vla_tasks.get("vqa_answer", 0) > 0):
            raise ValueError("VQA source weights and raw vqa_answer require mixed_training")
        if self.vqa_source_weights and (len(self.vqa_source_weights) != len(self.train_datasets)
                or any(not math.isfinite(weight) or weight <= 0 for weight in self.vqa_source_weights)):
            raise ValueError("vqa_source_weights must match train_datasets with finite positive weights")
        if self.action_adapter not in ("continuous", "mlp"):
            raise ValueError("action_adapter must be continuous or mlp")
        if self.action_dim:
            from juice.training.objectives.vla import validate_tasks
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
            if (self.action_dim and not self.mixed_training) or self.img_known_inpaint:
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

    def _validate_diagnostics(self) -> None:
        for name in ("profile_steps", "data_profile_every"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.profile_image_io) is not bool or (self.profile_image_io and (
                not self.mixed_training or self.profile_steps == 0 or self.data_profile_every == 0)):
            raise ValueError("profile_image_io requires mixed training and sampled step profiling")
        if type(self.profile_tail) is not bool or (self.profile_tail and self.profile_steps == 0):
            raise ValueError("profile_tail requires boolean opt-in and positive profile_steps")
        profiled_steps = min(self.num_steps, self.profile_steps)
        if (type(self.profile_trace_steps) is not int or not 0 <= self.profile_trace_steps <= 8
                or (self.profile_trace_steps and profiled_steps < 100 + self.profile_trace_steps)):
            raise ValueError("profile_trace_steps must be 0..8, with training/profiling covering the window after step 100")
        if type(self.profile_gc_objects) is not bool or (
                self.profile_gc_objects and (not self.profile_tail or profiled_steps <= 100)):
            raise ValueError("profile_gc_objects requires boolean opt-in and tail diagnostics beyond step 100")

    @property
    def train_only_without_validation(self) -> bool:
        return (self.trajectory_only_training and self.validation_every == 0
                and self.validation_trajectory_episodes == 0)

    def validate_training_monitoring(self, *, locked: bool = False) -> None:
        if not self.tensorboard or (not self.validation_every and not (locked or self.train_only_without_validation)):
            raise ValueError("training requires tensorboard=true and validation_every>0 except for explicit train-only runs")

    def validate_batch_size(self, world_size: int) -> None:
        if type(world_size) is not int or world_size <= 0:
            raise ValueError("world_size must be a positive integer")
        expected = self.micro_batch_size * self.grad_accum_steps * world_size
        if self.batch_size != expected:
            raise ValueError(f"batch_size {self.batch_size} != micro {self.micro_batch_size} x accum "
                             f"{self.grad_accum_steps} x GPUs {world_size} = {expected}")
