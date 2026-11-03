"""Inference from current uflow checkpoints, independent of simulator runtimes."""

from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageOps

from juice.data.trajectories.language import require_english_text
from juice.data.trajectories.normalization import denormalize_action, normalization_parameters
from juice.heads import ParallelTextHead, clean_answer, first_eos_answer
from juice.model import MMRiT, MMRiTConfig
from juice.representations import T5TextEncoder, build_image_encoder
from juice.train.vla import TASKS
from juice.vla_sampling import sample_vla


class CheckpointPolicy:
    def __init__(self, model, config, normalizations, image_encoder, text_encoder,
                 *, steps=20, seed=0, text_head=None, checkpoint=None, weight_variant="ema"):
        if type(steps) is not int or steps <= 0:
            raise ValueError("inference steps must be a positive integer")
        if (model.cfg.action_dim <= 0 or model.cfg.action_representation != "continuous"
                or model.cfg.action_mode not in ("fixed", "padded")):
            raise ValueError("evaluation requires the fixed/padded continuous-action uflow model")
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        self.config, self.steps = config, steps
        self.image_encoder, self.text_encoder, self.text_head = image_encoder, text_encoder, text_head
        self.normalizations = {}
        for source, normalization in normalizations.items():
            resolved, scale, _ = normalization_parameters(normalization)
            if resolved["mode"] != model.cfg.action_normalization:
                raise ValueError(f"{source}: checkpoint normalization mode mismatch")
            if scale.numel() > model.cfg.action_dim or (
                    model.cfg.action_mode == "fixed" and scale.numel() != model.cfg.action_dim):
                raise ValueError(f"{source}: checkpoint native action width mismatch")
            self.normalizations[source] = resolved
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        keys = list(self.normalizations)
        self.metadata = {
            "framework": "uflow", "checkpoint": str(checkpoint) if checkpoint else None,
            "weight_variant": weight_variant, "action_chunk_size": config.action_horizon,
            "action_num_inference_steps": steps, "sampler": "euler",
            "available_unnorm_keys": keys, "default_unnorm_key": keys[0] if len(keys) == 1 else None,
            "proprio_enabled": False, "camera_roles": ["main"], "image_count": 1,
            "observation_image_size": [config.image_size, config.image_size],
            "text_canvas": config.text_canvas, "action_model_dim": model.cfg.action_dim,
            "action_contracts": self.normalizations,
        }
        if len(keys) == 1:
            self.metadata.update(self.action_metadata(keys[0]))

    @classmethod
    def from_checkpoint(cls, checkpoint, *, device="cuda", weights="ema", steps=20, seed=0,
                        text_head=None, unnorm_key=None):
        if weights not in ("model", "ema", "ema_fast"):
            raise ValueError("weights must select model, ema or ema_fast explicitly")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        architecture = MMRiTConfig(**payload["architecture"])
        expected = list(TASKS)[:architecture.num_objectives]
        if payload.get("objective_names") != expected:
            raise ValueError("checkpoint objective order is not compatible with current uflow")
        with torch.device("meta"):
            model = MMRiT(architecture)
        model.load_state_dict(payload[weights], strict=True, assign=True)
        from juice.model import sincos_2d

        model.pos_embed = sincos_2d(architecture.hidden_size, architecture.image_grid).unsqueeze(0)
        model.to(device)
        config = SimpleNamespace(**payload["config"])
        normalizations = payload.get("trajectory_normalization", {})
        if unnorm_key is not None:
            if unnorm_key not in normalizations:
                raise ValueError("unnorm_key must exist in checkpoint trajectory_normalization")
            normalizations = {unnorm_key: normalizations[unnorm_key]}
        return cls(model, config, normalizations,
                   build_image_encoder(config.image_space).to(device).eval().requires_grad_(False),
                   T5TextEncoder(canvas=config.text_canvas).to(device).eval().requires_grad_(False),
                   steps=steps, seed=seed, checkpoint=checkpoint, weight_variant=weights,
                   text_head=ParallelTextHead.from_folder(text_head).to(device).eval().requires_grad_(False)
                   if text_head is not None else None)

    def action_metadata(self, source):
        contract = self.normalizations[source]
        native = normalization_parameters(contract)[1].numel()
        dual_arm = [f"{arm}_{field}" for arm in ("left", "right")
                    for field in [*(f"joint_{number}" for number in range(1, 7)), "gripper"]]
        qpos = (contract.get("fields") == dual_arm
                and contract.get("semantics") in ("absolute_observed_joint_target",
                                                 "absolute_observed_joint_target_with_master_gripper"))
        return {"action_native_dim": native,
                "action_format": "holobrain_joint_qpos" if qpos else "source_native",
                "action_fields": contract.get("fields"), "action_semantics": contract.get("semantics")}

    def _encode(self, images, texts, *, domain, native_dim=0):
        if not images or len(images) != len(texts):
            raise ValueError("pass one image per nonempty text batch")
        if domain == "trajectory":
            texts = [require_english_text(text, "trajectory English instruction") for text in texts]
        elif domain == "vqa":
            if any(not isinstance(text, str) or not text.strip() for text in texts):
                raise ValueError("VQA questions must be nonempty text")
            texts = [text.strip() for text in texts]
        else:
            raise ValueError("unknown inference domain")
        tokenizer = self.text_encoder.tokenizer
        if callable(tokenizer):
            tokenized = tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
            unknown = getattr(tokenizer, "unk_token_id", None) if domain == "trajectory" else None
            if any(len(ids) > self.config.text_canvas or (unknown is not None and unknown in ids) for ids in tokenized):
                raise ValueError("instruction exceeds text_canvas or contains unknown tokens; no truncation")
        text_batch = self.text_encoder.tokenize(texts).to(self.device)
        pixels = []
        for image in images:
            if isinstance(image, np.ndarray):
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError("observation images must be uint8 RGB [H,W,3]")
                image = Image.fromarray(image)
            with image.convert("RGB") as rgb:
                size = (self.config.image_size, self.config.image_size)
                with (ImageOps.pad(rgb, size) if domain == "trajectory"
                      else rgb.resize(size, Image.Resampling.BICUBIC)) as processed:
                    pixels.append(torch.from_numpy(np.array(processed, copy=True)).permute(2, 0, 1).float() / 255)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            vision = self.image_encoder(torch.stack(pixels).to(self.device))
            instruction = self.text_encoder.encode(text_batch, dtype=vision.dtype)
        count = len(images)
        encoded = {"V": torch.zeros_like(vision), "L": torch.zeros_like(instruction),
                   "A": torch.zeros(count, self.config.action_horizon, self.model.cfg.action_dim, device=self.device),
                   "current_vision": vision, "instruction": instruction,
                   "current_vision_mask": torch.ones(vision.shape[:2], device=self.device, dtype=torch.bool),
                   "instruction_mask": text_batch.valid,
                   "goal_vision": torch.zeros_like(vision),
                   "goal_valid": torch.zeros(vision.shape[:2], device=self.device, dtype=torch.bool),
                   "goal_present": torch.zeros(count, device=self.device, dtype=torch.bool)}
        encoded["valid"] = {modality: torch.ones(encoded[modality].shape[:2], device=self.device, dtype=torch.bool)
                            for modality in "VLA"}
        encoded["present"] = {modality: torch.zeros(count, device=self.device, dtype=torch.bool) for modality in "VLA"}
        if self.model.cfg.action_mode == "padded":
            encoded["action_native_dims"] = torch.full((count,), native_dim, device=self.device, dtype=torch.long)
        return encoded

    @torch.inference_mode()
    def predict_action(self, examples, unnorm_key=None, num_ddim_steps=None, do_sample=False, use_ddim=True):
        steps = self.steps if num_ddim_steps is None else num_ddim_steps
        if type(steps) is not int or steps <= 0:
            raise ValueError("inference steps must be a positive integer")
        if do_sample or use_ddim is not True:
            raise ValueError("only the configured Euler sampler is supported; legacy DDIM field selects step count")
        source = unnorm_key or self.metadata["default_unnorm_key"]
        if source not in self.normalizations:
            raise ValueError("select an explicit unnorm_key from checkpoint normalization contracts")
        if not examples or any(len(example.get("image", [])) != 1 for example in examples):
            raise ValueError("uflow policy requires a single main-camera image per example")
        native = normalization_parameters(self.normalizations[source])[1].numel()
        encoded = self._encode([example["image"][0] for example in examples],
                               [example["lang"] for example in examples], domain="trajectory", native_dim=native)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            result = sample_vla(self.model, encoded, task="action_policy", steps=steps, generator=self.generator,
                                noise_scales={"V": self.config.noise_scale, "L": self.config.text_noise_scale,
                                              "A": self.config.action_noise_scale})
        normalized = result["A"][..., :native].float()
        return {"actions": denormalize_action(normalized, self.normalizations[source]).cpu().numpy()}

    @torch.inference_mode()
    def answer(self, images, questions):
        if self.text_head is None:
            raise ValueError("VQA requires a trained compatible text head; T5 encoder states are not token answers")
        if list(TASKS).index("vqa_answer") >= self.model.cfg.num_objectives:
            raise ValueError("checkpoint has no VQA objective slot")
        encoded = self._encode(images, questions, domain="vqa")
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            sampled = sample_vla(self.model, encoded, task="vqa_answer", steps=self.steps, generator=self.generator,
                                 noise_scales={"V": self.config.noise_scale, "L": self.config.text_noise_scale,
                                               "A": self.config.action_noise_scale})
            tokens = self.text_head(sampled["L"]).argmax(-1).cpu()
        return [clean_answer(self.text_encoder.decode(first_eos_answer(row, 0, self.config.qa_answer_window)))
                for row in tokens]
