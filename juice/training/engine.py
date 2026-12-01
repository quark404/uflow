"""The training loop (pretraining, SFT and task fine-tuning use the same loop).

One optimizer step = grad_accum_steps micro-batches on every GPU:
    1. encode the micro-batch with the frozen encoders (bfloat16 autocast, no gradient)
    2. loss under bfloat16 autocast: original V/L uses micro-batch means;
       mixed trajectory targets use all-rank domain/window denominators
    3. backward (DDP synchronizes the gradients only on the last micro-batch)
then: learning rate (linear warmup from 1e-6, then constant or cosine decay), gradient clipping at
max_grad_norm, fused AdamW (beta1 0.9), and two EMA copies of the weights.

TF32 is on for matmuls and convolutions. DDP and compilation follow the training configuration.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import stat
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist

from juice.utils.distributed import init_process_group

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.representations import (
    IMAGE_SPACES, T5TextEncoder, TextBatch, build_image_encoder, compile_siglip2_encoder, to_unit_range,
)
from juice.training.checkpoint import (
    check_loss_reduction, check_trajectory_resume, checkpoint_payload, load_backbone_weights, load_posttrain_weights,
    load_weights,
    loss_reduction_name, prune_checkpoints, resolve_checkpoint_model_config, save_checkpoint,
)
from juice.training.config import TrainConfig
from juice.dataloader.vqa.webdataset import make_loader
from juice.training.objectives.loss import joint_flow_loss
from juice.training.monitoring.metrics import step_usage, training_loss_fields
from juice.training.monitoring.profiling import check_cuda_headroom
from juice.training.monitoring.tensorboard import (
    check_tensorboard_available, create_tensorboard_writer, write_training_scalars, write_validation_scalars,
)

WARMUP_START_LR = 1e-6


def lr_at(cfg: TrainConfig, step: int) -> float:
    if step < cfg.warmup_steps:
        return WARMUP_START_LR + (step + 1) / max(cfg.warmup_steps, 1) * (cfg.learning_rate - WARMUP_START_LR)
    if cfg.lr_schedule == "cosine":
        progress = min((step + 1 - cfg.warmup_steps) / (cfg.num_steps - cfg.warmup_steps), 1.0)
        return cfg.min_learning_rate + (cfg.learning_rate - cfg.min_learning_rate) * (1.0 + math.cos(math.pi * progress)) / 2.0
    return cfg.learning_rate


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float, *,
               parameter_lists=None, profiler=None) -> None:
    if profiler is None:
        ema_params = [parameter.data for parameter in ema.parameters()] if parameter_lists is None else parameter_lists[0]
        torch._foreach_mul_(ema_params, decay)
        model_params = [parameter.detach() for parameter in model.parameters()] if parameter_lists is None else parameter_lists[1]
        torch._foreach_add_(ema_params, model_params, alpha=1.0 - decay)
        return
    with profiler.phase("ema_parameter_views", cuda=False):
        ema_params = [parameter.data for parameter in ema.parameters()] if parameter_lists is None else parameter_lists[0]
    with profiler.phase("ema_mul"):
        torch._foreach_mul_(ema_params, decay)
    with profiler.phase("ema_parameter_views", cuda=False):
        model_params = [parameter.detach() for parameter in model.parameters()] if parameter_lists is None else parameter_lists[1]
    with profiler.phase("ema_add"):
        torch._foreach_add_(ema_params, model_params, alpha=1.0 - decay)


def build_model(cfg: TrainConfig) -> MMRiT:
    num_objectives = 12
    if cfg.action_dim:
        from juice.training.objectives.vla import TASKS

        num_objectives = max(12, max(list(TASKS).index(name) + 1 for name in cfg.vla_tasks))
    if cfg.num_objectives is not None:
        if cfg.num_objectives < num_objectives:
            raise ValueError("num_objectives is too small for the selected tasks")
        num_objectives = cfg.num_objectives

    model = MMRiT(MMRiTConfig(image_latent_dim=IMAGE_SPACES[cfg.image_space].latent_dim,
        hidden_size=cfg.hidden_size, depth=cfg.depth, num_heads=cfg.num_heads, head_dim=cfg.head_dim,
        action_dim=cfg.action_dim, action_adapter=cfg.action_adapter, action_hidden_dim=cfg.action_hidden_dim,
        state_dim=getattr(cfg, "state_dim", 0),
        action_mode=cfg.action_mode, action_fields=cfg.action_fields, action_layouts=cfg.action_layouts,
        action_normalization=getattr(cfg, "action_normalization", "bounded"),
        num_objectives=num_objectives, use_objective_embedding=cfg.use_objective_embedding,
        action_representation=cfg.action_representation),
        sdpa_backend=cfg.mmrit_sdpa_backend)
    model.trajectory_checkpoint_every = cfg.trajectory_checkpoint_every
    return model


def wrap_distributed_model(model, cfg: TrainConfig, local_rank: int):
    """Skip unused-parameter discovery when a covered trajectory graph always synchronizes.

    Mixed windows start at a cycle boundary and contain whole cycles, including on resume.
    The non-checkpointed padded continuous trajectory graph backpropagates through all
    three output heads and their shared conditioning, even for masked targets.
    """
    mixed_pre = cfg.mixed_training and cfg.language_protocol == "pre"
    trajectory_sync_covers_all_parameters = (
        mixed_pre and not cfg.trajectory_only_training and cfg.mixed_domain_cycle[-1] == "trajectory"
        and cfg.action_mode == "padded" and cfg.action_adapter == "continuous"
        and not cfg.use_objective_embedding and not cfg.trajectory_checkpoint_every
    )
    return torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], gradient_as_bucket_view=cfg.ddp_gradient_as_bucket_view,
        find_unused_parameters=mixed_pre and not trajectory_sync_covers_all_parameters,
        bucket_cap_mb=cfg.ddp_bucket_cap_mb)


@torch.no_grad()
def encode_micro_batch(batch: dict, device, image_encoder, text_encoder, need_known: bool, *,
                       non_blocking=False, merge_text=False, has_qa=None) -> dict:
    """Frozen-encoder states of one micro-batch (bfloat16 autocast, as in the paper's runs)."""
    device = torch.device(device)
    tb = TextBatch.from_ids(batch["input_ids"].to(device, non_blocking=non_blocking),
                           batch["attention_mask"].to(device, non_blocking=non_blocking))
    spans = batch["answer_tok_start"].to(device, non_blocking=non_blocking)
    out = {"text": tb, "spans": spans, "qa_window": batch.get("qa_window")}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out["img"] = image_encoder(to_unit_range(batch["pixel_values"].to(device, non_blocking=non_blocking)))
        out["qa_cond"] = None
        if has_qa is None:
            has_qa = bool((spans >= 1).any())
        if has_qa:
            # Condition states of QA rows: T5 states of "question prefix + EOS" alone,
            # so the clean prefix slots carry no information about the answer.
            pos = torch.arange(tb.ids.shape[1], device=device)[None, :]
            start = spans.clamp(min=0)[:, None]
            prefix_ids = torch.where(pos < start, tb.ids, torch.zeros_like(tb.ids))
            condition = TextBatch.from_ids(prefix_ids, pos < start + 1)
            if merge_text:
                combined = TextBatch(*(torch.cat((target, prefix)) for target, prefix in zip(tb, condition)))
                features = text_encoder.encode(combined, dtype=torch.bfloat16)
                out["txt"], out["qa_cond"] = features.chunk(2)
            else:
                out["txt"] = text_encoder.encode(tb, dtype=torch.bfloat16)
                out["qa_cond"] = text_encoder.encode(condition, dtype=torch.bfloat16)
        else:
            out["txt"] = text_encoder.encode(tb, dtype=torch.bfloat16)
        out["img_known"] = out["img_in"] = None
        if need_known:
            if "img_known_patches" not in batch:
                raise RuntimeError("img_known_inpaint is on, but the data has no img_known_patches sidecar")
            out["img_known"] = batch["img_known_patches"].to(device)
            out["img_in"] = image_encoder(to_unit_range(batch["img_input"].to(device)))
    if out["qa_window"] is not None:
        out["qa_window"] = out["qa_window"].to(device)
    return out


def micro_step_loss(model, enc: dict, cfg: TrainConfig, *, loss_normalization=None, profiler=None,
                    record_eef8_diagnostics=False) -> tuple[torch.Tensor, dict]:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if cfg.action_dim:
            from juice.training.objectives.vla import vla_flow_loss
            options = {"profiler": profiler} if profiler is not None else {}
            if record_eef8_diagnostics:
                options["record_eef8_diagnostics"] = True
            if getattr(cfg, "mixed_defer_metrics", False) and not enc.get("image_text", False):
                if not cfg.mixed_training or loss_normalization is None:
                    raise ValueError("mixed_defer_metrics requires mixed window normalization")
                return vla_flow_loss(model, enc, cfg, loss_normalization=loss_normalization, reduce_metrics=False, **options)
            return vla_flow_loss(model, enc, cfg, loss_normalization=loss_normalization, **options)
        return joint_flow_loss(
            model, enc["img"], enc["txt"], enc["text"], cfg, enc["spans"], enc["qa_cond"],
            qa_window_row=enc["qa_window"], img_known=enc["img_known"], img_x0_in=enc["img_in"],
        )


def training_summary(cfg: TrainConfig, world_size: int) -> dict:
    """Describe unsharded training state without loading data, weights or CUDA."""
    cfg.validate_batch_size(world_size)
    unresolved = bool(cfg.posttrain_from)
    if unresolved:
        parameter_count = parameter_bytes = None
    else:
        with torch.device("meta"):
            model = build_model(cfg)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    return {
        "architecture": {name: getattr(cfg, name) for name in ("hidden_size", "depth", "num_heads", "head_dim")},
        "parameter_count": parameter_count,
        "parameter_bytes": parameter_bytes,
        "minimum_model_state_bytes_per_rank": parameter_bytes * 6 if parameter_bytes is not None else None,
        "checkpoint_architecture_unresolved": unresolved,
        "excluded_memory": ["frozen_encoders", "activations", "ddp_buffers", "allocator_workspace"],
        "world_size": world_size,
        "global_batch_size": cfg.batch_size,
        "micro_batch_size": cfg.micro_batch_size,
        "grad_accum_steps": cfg.grad_accum_steps,
        "num_steps": cfg.num_steps,
        "planned_samples": cfg.batch_size * cfg.num_steps,
        "hardware_validated": False,
    }


def runtime_stop_reason(cfg: TrainConfig, elapsed: float, stop_requested: bool) -> str | None:
    if stop_requested:
        return "stop_file"
    if cfg.max_runtime_seconds is not None and elapsed >= cfg.max_runtime_seconds - cfg.checkpoint_reserve_seconds:
        return "time_budget"
    return None


def finish_mixed_preparation(loader, rank, training_world_size):
    if rank >= training_world_size:
        if loader.validation is not None:
            loader.validation.close()
        if "trajectory" in loader.loaders:
            loader.loaders["trajectory"].dataset.dataset.close()
        print(json.dumps({"event": "preparation_helper_finished", "rank": rank}), flush=True)
        return False
    os.environ["WORLD_SIZE"] = str(training_world_size)
    return True


def ensure_short_tmpdir_for_shm() -> None:
    """Keep PyTorch's named shared-memory socket inside the Unix path limit."""
    original = next((value for name in ("TMPDIR", "TEMP", "TMP") if (value := os.environ.get(name))), None)
    if original is None:
        return
    absolute = original if os.path.isabs(original) else os.path.join(os.getcwd(), original)
    if (len(os.fsencode(absolute)) <= 48
            and os.path.isdir(original) and os.access(original, os.W_OK | os.X_OK)):
        return

    uid = os.getuid()
    fallback = Path("/tmp") / f"u_{uid}"
    fallback.mkdir(mode=0o700, exist_ok=True)
    directory = fallback.lstat()
    if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid != uid
            or stat.S_IMODE(directory.st_mode) != 0o700 or not os.access(fallback, os.W_OK | os.X_OK)):
        raise RuntimeError(f"PyTorch file_system sharing requires {fallback} to be a writable, owner-only directory; "
                           "set TMPDIR to a writable path of at most 48 bytes")
    os.environ["TMPDIR"] = str(fallback)
    tempfile.tempdir = str(fallback)
    print(json.dumps({"event": "trajectory_shm_tmpdir_fallback", "original": original, "tmpdir": str(fallback)}),
          flush=True)


def train(cfg: TrainConfig, resume: str | None = None, max_steps: int | None = None,
          training_world_size: int | None = None, *, verified=None) -> None:
    if cfg.trajectory_config and cfg.trajectory_worker_sharing_strategy == "file_system":
        ensure_short_tmpdir_for_shm()
    with contextlib.ExitStack() as resources:
        _train(cfg, resume, max_steps, resources, training_world_size=training_world_size, verified=verified)


def _log_trajectory_nofile(soft, hard, target):
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        cpu_quota = None if quota == "max" else int(quota) / int(period)
    except OSError:
        cpu_quota = None
    try:
        shm = os.statvfs("/dev/shm")
        shm_available = shm.f_bavail * shm.f_frsize
    except OSError:
        shm_available = None
    print(json.dumps({"event": "trajectory_nofile", "soft": soft, "hard": hard, "target": target,
                      "cpu_affinity_cores": len(os.sched_getaffinity(0)), "cpu_quota_cores": cpu_quota,
                      "dev_shm_available_bytes": shm_available}), flush=True)


def _train(cfg, resume, max_steps, resources, training_world_size=None, *, verified=None):
    run_started = time.monotonic()
    if cfg.compile_model and cfg.mmrit_sdpa_backend == "cudnn" and torch.__version__.startswith("2.7."):
        raise RuntimeError("PyTorch 2.7 with compiled cuDNN attention fails on the local H20 stack; use the tested 2.8 runtime")
    preparation_world = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    world = preparation_world if training_world_size is None else training_world_size
    if type(world) is not int or not 1 <= world <= preparation_world:
        raise ValueError("training_world_size must be between 1 and launched world_size")
    if training_world_size is not None:
        if not cfg.mixed_training or dist.is_initialized() or "RANK" not in os.environ:
            raise ValueError("separate preparation ranks require fresh torchrun mixed training")
        if cfg.data_preparation_ranks != preparation_world:
            raise ValueError("separate preparation requires data_preparation_ranks equal to launched world_size")
    elif cfg.data_preparation_ranks is not None and cfg.data_preparation_ranks > preparation_world:
        raise ValueError("data_preparation_ranks cannot exceed launched world_size")
    cfg.validate_batch_size(world)
    check_tensorboard_available(cfg)
    payload = torch.load(resume, map_location="cpu", weights_only=True, mmap=True) if resume else None
    start_step = int(payload["step"]) if payload is not None else 0
    end_step = cfg.num_steps if max_steps is None else min(cfg.num_steps, start_step + max_steps)
    gc_resume_experiment = (os.environ.get("JUICE_GC_RESUME_EXPERIMENT") == "1"
                            and cfg.gc_after_first_step == "freeze" and not cfg.profile_gc_objects)
    if resume and (cfg.gc_after_first_step != "off" or cfg.profile_gc_objects) and not gc_resume_experiment:
        raise ValueError("GC diagnostic experiments require a fresh training run")
    if payload is not None:
        check_loss_reduction(cfg, payload)
        if cfg.train_only_without_validation and payload.get("validation_split_sha256") is not None:
            raise ValueError("cannot resume a checkpoint with a validation split as a train-only run")
    posttrain_payload = (torch.load(cfg.posttrain_from, map_location="cpu", weights_only=True, mmap=True)
                         if cfg.posttrain_from and not resume else None)
    checkpoint = payload if resume else posttrain_payload
    if checkpoint is not None:
        cfg = resolve_checkpoint_model_config(cfg, checkpoint["architecture"], checkpoint["model"])
    del checkpoint
    loader = data = validation = None
    normalization_contract = {}
    if cfg.image_text_only_training and (payload is not None or posttrain_payload is not None):
        normalization_contract = (payload if payload is not None else posttrain_payload)["trajectory_normalization"]
    if cfg.trajectory_config:
        from juice.dataloader.trajectory.loader import configure_trajectory_nofile, validate_training_sources

        soft, hard = configure_trajectory_nofile(cfg.trajectory_nofile_soft_limit)
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            _log_trajectory_nofile(soft, hard, cfg.trajectory_nofile_soft_limit)

        source_layouts = {} if verified is None else verified.camera_layouts
        normalization_contract = (validate_training_sources(
            cfg.trajectory_config, cfg.action_normalization, camera_layouts=source_layouts,
            action_padding_mask_mode=cfg.action_padding_mask_mode, state_dim=cfg.state_dim)
            if verified is None else verified.normalization)
        if cfg.source_camera_layouts and cfg.source_camera_layouts != source_layouts:
            raise ValueError("training source_camera_layouts must match the selected source declarations")
        cfg.source_camera_layouts = source_layouts
        if cfg.eef8_diagnostics != "off":
            from juice.training.monitoring.eef8_diagnostics import validate_eef8_diagnostic_sources

            validate_eef8_diagnostic_sources(normalization_contract, cfg.eef8_diagnostics)
    if payload is not None:
        check_trajectory_resume(cfg, payload, normalization_contract)
    if cfg.mixed_training:
        from juice.model.representations import load_tokenizer
        from juice.dataloader.common.preparation import collective_preparation
        from juice.dataloader.mixed import make_mixed_loader

        rank = int(os.environ.get("RANK", 0))
        with collective_preparation(rank, preparation_world, io_threads=cfg.data_preparation_threads,
                                    io_readahead=cfg.data_preparation_readahead,
                                    worker_ranks=cfg.data_preparation_ranks) as preparation:
            preparation.agree(cfg.to_dict())
            tokenizer = preparation.checked(lambda: load_tokenizer(canvas=cfg.text_canvas))
            loader = make_mixed_loader(cfg, min(rank, world - 1), world, tokenizer,
                                       resume_key=start_step, preparation=preparation,
                                       **({"verified": verified} if verified is not None else {}))
            if payload is not None and loader.validation is not None:
                def check_validation_split():
                    saved = payload.get("validation_split_sha256")
                    if saved is not None and saved != loader.validation.fingerprint:
                        raise ValueError("checkpoint validation split differs from the current data")
                    if cfg.mixed_streaming_image_text and saved is None:
                        raise ValueError("streaming validation resume requires a checkpoint with its split fingerprint")

                preparation.checked(check_validation_split)
        if training_world_size is not None:
            if not finish_mixed_preparation(loader, rank, world):
                return
        if rank == 0:
            print(json.dumps({"event": "data_filtered_before_cuda", "seconds": time.monotonic() - run_started,
                              "policy": "verified_recipe" if verified is not None else "configured_data_preparation",
                              "preparation_ranks": preparation.worker_ranks, "training_ranks": world,
                              "preparation_io_threads": cfg.data_preparation_threads,
                              "preparation_readahead": cfg.data_preparation_readahead}), flush=True)
        prefetch_started = time.monotonic()
        resources.callback(loader.close)
        data = resources.enter_context(contextlib.closing(iter(loader)))
        validation = loader.validation
        interval = cfg.validation_every
        start_validation = validation is not None and interval > 0 and end_step // interval > start_step // interval
        if validation is not None:
            resources.callback(validation.close)
        if start_validation:
            validation.start()
        if rank == 0:
            print(json.dumps({"event": "data_prefetch_started", "seconds": time.monotonic() - prefetch_started,
                              "workers_per_domain_per_rank": cfg.num_workers,
                              "prefetch_batches_per_worker": cfg.prefetch,
                              "validation_workers_started": start_validation}), flush=True)
    distributed = "RANK" in os.environ
    owns_process_group = distributed and not dist.is_initialized()
    if owns_process_group:
        init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    check_cuda_headroom(device, float(os.environ.get("JUICE_MIN_FREE_GPU_GIB", "0")))
    torch.manual_seed(cfg.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(cfg.output_dir) / cfg.run_name
    ckpt_dir = out_dir / "checkpoints"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        if validation is not None:
            (out_dir / "validation_split.json").write_text(
                json.dumps({**validation.manifest, "split_sha256": validation.fingerprint}, indent=2))
        print(json.dumps({"event": "initializing", "run_directory": str(out_dir),
                          "backbone_initialization": ("resume" if resume else "posttrain_raw" if cfg.posttrain_from
                                                      else "weights" if cfg.init_from else "random")}), flush=True)
    tensorboard_writer = create_tensorboard_writer(cfg, out_dir, rank, start_step)
    if tensorboard_writer is not None:
        resources.callback(tensorboard_writer.close)
        print(json.dumps({"event": "tensorboard_ready", "log_directory": tensorboard_writer.log_dir,
                          "rank": rank, "flush_seconds": 30}), flush=True)

    text_encoder = image_encoder = None
    if not cfg.action_dim or cfg.trajectory_config or cfg.image_text_only_training:
        text_encoder = (T5TextEncoder(canvas=cfg.text_canvas)
                        if cfg.trajectory_config or cfg.image_text_only_training else T5TextEncoder()).to(device)
        image_encoder = build_image_encoder(cfg.image_space).to(device)
        if cfg.compile_vision_encoder:
            image_encoder = compile_siglip2_encoder(image_encoder)
    model = build_model(cfg).to(device)
    opt_state = None
    if resume:
        from juice.model.action_schema import check_action_checkpoint
        check_action_checkpoint(model.cfg, payload.get("architecture", {}), payload["model"])
        if cfg.action_dim and "objective_names" in payload:
            from juice.training.objectives.vla import TASKS

            if payload["objective_names"] != list(TASKS)[:model.cfg.num_objectives]:
                raise ValueError("checkpoint objective_names mismatch; task IDs cannot be reordered on resume")
        model.load_state_dict(payload["model"], strict=True)
        start_step, opt_state = int(payload["step"]), payload["optimizer"]
    elif cfg.posttrain_from:
        load_posttrain_weights(model, cfg, normalization_contract, cfg.posttrain_from, payload=posttrain_payload)
        del posttrain_payload
        if rank == 0:
            print(json.dumps({"event": "posttrain_raw_loaded", "checkpoint": cfg.posttrain_from,
                              "use_objective_embedding": cfg.use_objective_embedding,
                              "num_objectives": cfg.num_objectives}), flush=True)
    elif cfg.init_from:
        if (cfg.action_mode == "heterogeneous"
                or cfg.action_normalization == "hwm_affine" or cfg.state_dim) and not cfg.init_backbone_only:
            raise ValueError("use resume for a matching heterogeneous checkpoint, or init_backbone_only=true for explicit migration")
        weights = load_weights(cfg.init_from)
        if cfg.init_backbone_only:
            model.init_weights()
            load_backbone_weights(model, weights)
        elif cfg.action_dim:
            model.init_weights()
            if not cfg.use_objective_embedding:
                weights.pop("objective_embed.weight", None)
            missing, unexpected = model.load_state_dict(weights, strict=False)
            allowed = lambda k: k.startswith(("action.", "act_", "visual_role.", "language_role.", "objective_embed.")) or ".act_" in k
            if unexpected or any(not allowed(k) for k in missing):
                raise ValueError(f"incompatible initialization: missing={missing}, unexpected={unexpected}")
        else:
            model.load_state_dict(weights, strict=True)
    else:
        model.init_weights()
    ema = copy.deepcopy(model).requires_grad_(False)
    ema_fast = copy.deepcopy(model).requires_grad_(False)
    if resume:
        ema.load_state_dict(payload["ema"], strict=True)
        ema_fast.load_state_dict(payload["ema_fast"], strict=True)
        del payload
    raw_model = model

    if distributed:
        model = wrap_distributed_model(model, cfg, local_rank)
        if not resume:
            ema.load_state_dict(raw_model.state_dict())
            ema_fast.load_state_dict(raw_model.state_dict())
        if cfg.ddp_bf16_compress:
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

            model.register_comm_hook(state=None, hook=bf16_compress_hook)
    if cfg.compile_model:
        model = torch.compile(model)
    opt = torch.optim.AdamW(
        (p for p in raw_model.parameters() if p.requires_grad), lr=cfg.learning_rate,
        betas=(0.9, cfg.adam_beta2), weight_decay=cfg.weight_decay, fused=True,
    )
    # A resumed run reads a new data order (the resume step is part of the stream seed).
    if loader is None:
        if cfg.action_dim:
            from juice.dataloader.vla import make_vla_loader
            loader = make_vla_loader(cfg, rank, world, resume_key=start_step,
                                     tokenizer=text_encoder.tokenizer if text_encoder is not None else None)
        else:
            loader = make_loader(cfg, rank, world, text_encoder.tokenizer, resume_key=start_step)
    if data is None:
        data = iter(loader)
    log_file = resources.enter_context((out_dir / "log.jsonl").open("a")) if rank == 0 else None
    validation_log = resources.enter_context((out_dir / "validation.jsonl").open("a")) if rank == 0 and validation is not None else None
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.monotonic()
    done = start_step
    stop_reason = None
    validation_seconds = 0.
    if rank == 0:
        print(json.dumps({"event": "training_ready", "parameters": sum(parameter.numel() for parameter in raw_model.parameters()),
                          "world_size": world, "initialization_seconds": t_start - run_started,
                          "loss_reduction": loss_reduction_name(cfg),
                          "ddp_bf16_compress": distributed and cfg.ddp_bf16_compress,
                          "global_batch_size": cfg.batch_size, "micro_batch_size": cfg.micro_batch_size,
                          "grad_accum_steps": cfg.grad_accum_steps, "num_steps": cfg.num_steps}), flush=True)
    copy_stream = torch.cuda.Stream(device=device) if cfg.mixed_copy_stream else None
    cached_ema = cached_ema_fast = None
    if cfg.ema_cache_parameters:
        model_parameters = list(raw_model.parameters())
        cached_ema = (list(ema.parameters()), model_parameters)
        cached_ema_fast = (list(ema_fast.parameters()), model_parameters)
    tail_monitor = None
    step_trace = None
    if cfg.profile_trace_steps:
        from juice.training.monitoring.profiling import StepTraceWindow

        step_trace = resources.enter_context(StepTraceWindow(out_dir, rank, device, cfg.profile_trace_steps))
    if cfg.profile_tail:
        from juice.training.monitoring.profiling import StepTailMonitor

        tail_monitor = resources.enter_context(StepTailMonitor(out_dir, rank))
    gc_experiment = None
    if cfg.gc_after_first_step != "off" or cfg.profile_gc_objects:
        from juice.training.monitoring.profiling import GCExperiment

        def synchronize_gc():
            torch.cuda.synchronize(device)
            if distributed:
                dist.barrier()

        gc_experiment = resources.enter_context(GCExperiment(
            out_dir, rank, cfg.gc_after_first_step, cfg.profile_gc_objects, synchronize_gc,
            first_step=start_step + 1))
    compile_counts = None
    for step in range(start_step, end_step):
        from juice.training.monitoring.profiling import StepProfiler

        profiling = step - start_step < cfg.profile_steps
        if step_trace is not None:
            step_trace.begin_step(step + 1)
        profiler = StepProfiler(profiling, device, tail_monitor if profiling else None, step_trace,
                                track_data_wait=True)
        if tail_monitor is not None and profiling:
            tail_monitor.begin_step(step + 1, watchdog=step != start_step)
        step_started = time.monotonic()
        sums: dict[str, torch.Tensor] = {}
        record_eef8 = (cfg.eef8_diagnostics != "off"
                       and ((step + 1) % cfg.log_every == 0 or step == start_step or step + 1 == end_step))
        if cfg.mixed_training:
            from juice.dataloader.mixed import start_mixed_window

            batches = [profiler.next_batch(data, mixed=True) for _ in range(cfg.grad_accum_steps)]
            with profiler.phase("prepare_window", cuda=False):
                window, normalizations = start_mixed_window(batches, cfg, text_encoder.tokenizer, device)
            if copy_stream is not None:
                from juice.dataloader.transfer import PreparedWindowCopy

                window_copy = PreparedWindowCopy(window, device, copy_stream)
        for accum in range(cfg.grad_accum_steps):
            if profiler.tail_monitor is not None:
                tail_monitor.microbatch = accum
            loss_normalization = None
            if cfg.mixed_training:
                batch = batches[accum]
            else:
                batch = profiler.next_batch(data)
            if cfg.mixed_training:
                from juice.training.objectives.pre_vl import encode_batch

                prepared = window[accum] if copy_stream is None else window_copy.get(accum)
                with profiler.phase("encode"):
                    enc = encode_batch(prepared, device, image_encoder, text_encoder,
                                       non_blocking=cfg.mixed_non_blocking,
                                       merge_vision=cfg.mixed_merge_vision, merge_text=cfg.mixed_merge_text)
            elif cfg.trajectory_config:
                from juice.training.objectives.pre_vl import prepare_batch, encode_batch

                enc = encode_batch(prepare_batch(batch, cfg, text_encoder.tokenizer),
                                   device, image_encoder, text_encoder)
            elif cfg.action_dim:
                def move(x):
                    return {k: move(v) for k, v in x.items()} if isinstance(x, dict) else x.to(device)
                enc = move(batch)
            else:
                enc = encode_micro_batch(batch, device, image_encoder, text_encoder, cfg.img_known_inpaint)
            last = accum == cfg.grad_accum_steps - 1
            sync = contextlib.nullcontext() if (last or not distributed) else model.no_sync()
            with sync:
                with profiler.phase("forward_loss"):
                    options = {"profiler": profiler} if cfg.profile_tail and profiler.enabled else {}
                    if record_eef8:
                        options["record_eef8_diagnostics"] = True
                    if cfg.mixed_training:
                        loss_normalization = normalizations.for_microbatch(accum)
                    loss, metrics = micro_step_loss(model, enc, cfg, loss_normalization=loss_normalization, **options)
                with profiler.phase("backward_sync" if last and distributed else "backward_no_sync"):
                    (loss / cfg.grad_accum_steps).backward()
            if cfg.mixed_training:
                from juice.dataloader.mixed import mixed_metrics

                metrics = mixed_metrics(metrics, batch, cfg)
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + value.float()
        if cfg.mixed_training:
            normalizations.wait()
        if opt_state is not None:
            opt.load_state_dict(opt_state)
            opt_state = None
        lr = lr_at(cfg, step)
        for group in opt.param_groups:
            group["lr"] = lr
        params = [p for p in raw_model.parameters() if p.grad is not None]
        with profiler.phase("clip_grad"):
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, error_if_nonfinite=True)
        with profiler.phase("optimizer"):
            opt.step()
        with profiler.phase("zero_grad"):
            opt.zero_grad(set_to_none=not (distributed and cfg.ddp_gradient_as_bucket_view))
        with profiler.phase("ema"):
            if cfg.profile_tail or cfg.ema_cache_parameters:
                ema_profiler = profiler if cfg.profile_tail and profiler.enabled else None
                with profiler.phase("ema_slow"):
                    update_ema(ema, raw_model, cfg.ema_decay, parameter_lists=cached_ema, profiler=ema_profiler)
                with profiler.phase("ema_fast"):
                    update_ema(ema_fast, raw_model, cfg.ema_fast_decay, parameter_lists=cached_ema_fast, profiler=ema_profiler)
            else:
                update_ema(ema, raw_model, cfg.ema_decay)
                update_ema(ema_fast, raw_model, cfg.ema_fast_decay)

        with profiler.phase("step_synchronize", cuda=False):
            torch.cuda.synchronize(device)
        step_seconds = time.monotonic() - step_started
        done = step + 1
        if cfg.compile_model:
            from torch._dynamo.utils import counters

            counts = {"unique_graphs": counters["stats"]["unique_graphs"],
                      "graph_breaks": sum(counters["graph_break"].values())}
            if counts != compile_counts or done == 100 or done == end_step:
                print(json.dumps({"event": "compile_diagnostics", "step": done, "rank": rank,
                                  **counts}), flush=True)
            compile_counts = counts
        if profiler.enabled:
            phases = profiler.results()
            print(json.dumps({"event": "step_profile_rank", "step": done, "rank": rank,
                              "step_seconds": step_seconds, **phases}), flush=True)
            if profiler.data_samples:
                print(json.dumps({"event": "data_profile", "step": done, "rank": rank,
                                  "samples": profiler.data_samples}), flush=True)
            phase_names = sorted(phases)
            phase_values = torch.tensor([phases[name] for name in phase_names], device=device)
            if distributed:
                dist.all_reduce(phase_values, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(json.dumps({"event": "step_profile", "step": done, "aggregation": "max_per_phase_across_ranks",
                                  "note": "CPU and CUDA overlap; forward_loss may include loss collectives; backward_sync includes DDP",
                                  **dict(zip(phase_names, phase_values.tolist()))}), flush=True)
        stop_reason = runtime_stop_reason(cfg, time.monotonic() - run_started, rank == 0 and (out_dir / "STOP").exists())
        if distributed:
            stop_code = torch.tensor(2 if stop_reason == "stop_file" else int(stop_reason is not None), device=device)
            dist.all_reduce(stop_code, op=dist.ReduceOp.MAX)
            stop_reason = {0: None, 1: "time_budget", 2: "stop_file"}[int(stop_code)]
        final_step = done == end_step or stop_reason is not None
        if done % cfg.log_every == 0 or done == start_step + 1 or final_step:
            keys = sorted(sums)
            values = torch.stack([sums[k] for k in keys]) / cfg.grad_accum_steps
            if distributed:
                dist.all_reduce(values)
                values /= world
            usage = step_usage(profiler, step_seconds, torch.cuda.max_memory_allocated(device) / 2**30,
                               device, rank, world)
            if rank == 0:
                record = {"step": done, "lr": lr, "grad_norm": float(grad_norm),
                          "sec_per_step": (time.monotonic() - t_start - validation_seconds) / (done - start_step),
                          **usage}
                logged_metrics = training_loss_fields(dict(zip(keys, values.tolist())), cfg, world)
                record.update({key: round(value, 6) for key, value in logged_metrics.items()})
                if done % cfg.console_every == 0 or done == start_step + 1 or final_step:
                    print(json.dumps(record), flush=True)
                log_file.write(json.dumps(record) + "\n")
                log_file.flush()
                write_training_scalars(tensorboard_writer, record)
                if tensorboard_writer is not None and done == start_step + 1:
                    tensorboard_writer.flush()
        if tail_monitor is not None:
            tail_monitor.end_step()
        if step_trace is not None:
            step_trace.end_step(done)
        if gc_experiment is not None:
            gc_experiment.after_step(done, final=final_step)
        if validation is not None and done % cfg.validation_every == 0:
            validation_record = validation.run(raw_model, image_encoder, text_encoder, device, done)
            validation_seconds += validation_record["seconds"]
            if rank == 0:
                message = json.dumps(validation_record, allow_nan=False)
                print(message, flush=True)
                validation_log.write(message + "\n")
                validation_log.flush()
                write_validation_scalars(tensorboard_writer, validation_record)
        if cfg.save_checkpoints and (done % cfg.ckpt_every == 0 or done in cfg.ckpt_milestones or final_step):
            if rank == 0:
                checkpoint_started = time.monotonic()
                checkpoint_path = ckpt_dir / f"checkpoint_{done:06d}.pt"
                payload = checkpoint_payload(cfg, raw_model, ema, ema_fast, opt, done,
                                             trajectory_normalization=normalization_contract)
                if validation is not None:
                    payload["validation_split_sha256"] = validation.fingerprint
                save_checkpoint(payload, checkpoint_path)
                prune_checkpoints(ckpt_dir, cfg.save_keep, cfg.ckpt_milestones)
                print(json.dumps({"event": "checkpoint_saved", "step": done, "path": str(checkpoint_path),
                                  "seconds": time.monotonic() - checkpoint_started}), flush=True)
            if distributed:
                dist.barrier()
        if final_step:
            break
    if rank == 0:
        result = {"event": "training_finished", "step": done, "reason": stop_reason or "num_steps",
                  "elapsed_seconds": time.monotonic() - run_started, "validation_seconds": validation_seconds}
        if gc_experiment is not None:
            result["gc_maintenance_seconds_rank0"] = gc_experiment.maintenance_seconds
        (out_dir / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    if distributed:
        dist.barrier()
        if owns_process_group:
            dist.destroy_process_group()
