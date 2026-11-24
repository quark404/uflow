"""Inference from uflow checkpoints, independent of benchmark runtimes."""

from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageOps

from juice.dataloader.trajectory.common.language import require_english_text
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action, normalization_parameters
from juice.model.action import EEF8_SLOT_MASK, eef8_slot_mask, pad_actions, validate_action_padding_mask_mode
from juice.model.heads import ParallelTextHead, clean_answer, first_eos_answer
from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.representations import T5TextEncoder, build_image_encoder
from juice.training.objectives.vla import TASKS
from juice.model.vla_sampling import sample_vla
from juice.utils.mosaic import MOSAIC_SIZE, SINGLE_TOP, T_MOSAIC, camera_contract, source_camera_contract, t_mosaic


def checkpoint_language_protocol(config, action_dim):
    return config.get("language_protocol", "separate_v1") if action_dim else "pre"


def decode_text_states(states, logits, text_encoder, answer_window, diagnostics=None, spans=None):
    tokens = logits.argmax(-1).cpu()
    answers = []
    if diagnostics is not None:
        starts = torch.tensor(spans if spans is not None else [0] * len(states), device=logits.device)
        first_probabilities = logits[torch.arange(len(states), device=logits.device), starts].float().softmax(-1).cpu()
        latent_finite = torch.isfinite(states).flatten(1).all(1).cpu()
        logits_finite = torch.isfinite(logits).flatten(1).all(1).cpu()
        latent_rms = states.float().square().flatten(1).mean(1).sqrt().cpu()
    for index, row in enumerate(tokens):
        start = spans[index] if spans is not None else 0
        answer_ids = first_eos_answer(row, start, answer_window)
        decoded = text_encoder.decode(answer_ids)
        answer = clean_answer(decoded)
        answers.append(answer)
        if diagnostics is not None:
            diagnostics.append({
                "state_shape": list(states[index].shape),
                "state_finite": bool(latent_finite[index]),
                "logits_finite": bool(logits_finite[index]),
                "state_rms": float(latent_rms[index]) if latent_finite[index] else None,
                "answer_state_rms": float(states[index, start:start + answer_window].float().square().mean().sqrt()) if latent_finite[index] else None,
                "answer_start": start,
                "token_ids": row.tolist(),
                "answer_token_ids": answer_ids,
                "first_token": int(row[start]),
                "first_eos_probability": float(first_probabilities[index, 1]) if logits_finite[index] else None,
                "first_pad_probability": float(first_probabilities[index, 0]) if logits_finite[index] else None,
                "decoded_answer": decoded,
                "decoded_window_without_eos_stop": text_encoder.decode(row[start:start + answer_window].tolist()),
                "answer": answer,
                "empty_reason": (
                    "nonfinite" if not latent_finite[index] or not logits_finite[index]
                    else "first_eos" if not answer_ids
                    else "special_tokens_or_whitespace" if not decoded.strip()
                    else "answer_cleanup" if not answer
                    else None
                ),
            })
    return answers


class CheckpointPolicy:
    def __init__(self, model, config, normalizations, image_encoder, text_encoder,
                 *, steps=20, seed=0, text_head=None, checkpoint=None, weight_variant="ema", cfg_scale=None):
        if type(steps) is not int or steps <= 0:
            raise ValueError("inference steps must be a positive integer")
        if model.cfg.action_dim and (model.cfg.action_representation != "continuous"
                                     or model.cfg.action_mode not in ("fixed", "padded")):
            raise ValueError("evaluation requires the fixed/padded continuous-action uflow model")
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        self.config, self.steps = config, steps
        mask_mode = getattr(config, "action_padding_mask_mode", "none")
        validate_action_padding_mask_mode(mask_mode, model.cfg)
        self.eef8_slot_mask = mask_mode == EEF8_SLOT_MASK
        self.action_prediction_target = getattr(config, "action_prediction_target", "x")
        if self.action_prediction_target not in ("x", "v"):
            raise ValueError("checkpoint action_prediction_target must be x or v")
        self.camera_layout, self.cameras = camera_contract(getattr(config, "camera_layout", SINGLE_TOP),
                                                           getattr(config, "cameras", None))
        layouts = {name: layout for name, layout in getattr(config, "source_camera_layouts", {}).items()
                   if name in normalizations}
        for layout in layouts.values():
            camera_contract(layout)
        if T_MOSAIC in (self.camera_layout, *layouts.values()) and (
                config.image_size != MOSAIC_SIZE or config.image_space != "siglip2"):
            raise ValueError("t_mosaic_3view checkpoint requires 224px SigLIP2")
        self.language_protocol = checkpoint_language_protocol(vars(config), model.cfg.action_dim)
        self.cfg_scale = (3. if self.language_protocol == "pre" else 1.) if cfg_scale is None else cfg_scale
        if self.language_protocol == "separate_v1" and self.cfg_scale != 1.:
            raise ValueError("the historical separate-QA sampler has no pre time-swap guidance")
        self.image_encoder, self.text_encoder, self.text_head = image_encoder, text_encoder, text_head
        self.normalizations = {}
        for source, normalization in normalizations.items():
            resolved, scale, _ = normalization_parameters(normalization)
            if resolved["mode"] != model.cfg.action_normalization:
                raise ValueError(f"{source}: checkpoint normalization mode mismatch")
            if scale.numel() > model.cfg.action_dim or (
                    model.cfg.action_mode == "fixed" and scale.numel() != model.cfg.action_dim):
                raise ValueError(f"{source}: checkpoint native action width mismatch")
            if self.eef8_slot_mask:
                from juice.dataloader.trajectory.common.representation import validate_eef8_slot_source

                validate_eef8_slot_source(source, resolved, require_state=bool(model.cfg.state_dim))
            self.normalizations[source] = resolved
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        keys = list(self.normalizations)
        if len(keys) == 1 and keys[0] in layouts:
            self.camera_layout, self.cameras = camera_contract(layouts[keys[0]])
        self.metadata = {
            "framework": "uflow", "checkpoint": str(checkpoint) if checkpoint else None,
            "weight_variant": weight_variant, "action_chunk_size": config.action_horizon,
            "action_num_inference_steps": steps, "sampler": "euler",
            "action_prediction_target": self.action_prediction_target,
            "available_unnorm_keys": keys, "default_unnorm_key": keys[0] if len(keys) == 1 else None,
            "proprio_enabled": bool(model.cfg.state_dim),
            "camera_layout": self.camera_layout, "cameras": list(self.cameras),
            "camera_roles": ["main", *self.cameras[1:]], "image_count": len(self.cameras),
            "observation_image_size": [config.image_size, config.image_size],
            "text_canvas": config.text_canvas, "action_model_dim": model.cfg.action_dim,
            "action_contracts": self.normalizations,
        }
        if layouts:
            self.metadata["source_camera_layouts"] = layouts
        if self.eef8_slot_mask:
            self.metadata["action_padding_mask_mode"] = mask_mode
        if len(keys) == 1:
            self.metadata.update(self.action_metadata(keys[0]))

    @classmethod
    def from_checkpoint(cls, checkpoint, *, device="cuda", weights="ema", steps=20, seed=0,
                        text_head=None, unnorm_key=None, cfg_scale=None, frozen_components=None):
        if weights not in ("model", "ema", "ema_fast"):
            raise ValueError("weights must select model, ema or ema_fast explicitly")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        architecture = MMRiTConfig.from_checkpoint(payload["architecture"], payload[weights])
        expected = list(TASKS)[:architecture.num_objectives] if architecture.action_dim else []
        if payload.get("objective_names") != expected:
            raise ValueError("checkpoint objective order is not compatible with current uflow")
        with torch.device("meta"):
            model = MMRiT(architecture)
        model.load_state_dict(payload[weights], strict=True, assign=True)
        from juice.model.backbone import sincos_2d

        model.pos_embed = sincos_2d(architecture.hidden_size, architecture.image_grid).unsqueeze(0)
        model.to(device)
        config = SimpleNamespace(**payload["config"])
        normalizations = payload.get("trajectory_normalization", {})
        if unnorm_key is not None:
            if unnorm_key not in normalizations:
                raise ValueError("unnorm_key must exist in checkpoint trajectory_normalization")
            normalizations = {unnorm_key: normalizations[unnorm_key]}
        if frozen_components is None:
            image_encoder = build_image_encoder(config.image_space).to(device).eval().requires_grad_(False)
            text_encoder = T5TextEncoder(canvas=config.text_canvas).to(device).eval().requires_grad_(False)
            head = (ParallelTextHead.from_folder(text_head).to(device).eval().requires_grad_(False)
                    if text_head is not None else None)
        else:
            image_encoder = frozen_components.vision(config.image_space)
            text_encoder = frozen_components.text(config.text_canvas)
            head = frozen_components.head(text_head) if text_head is not None else None
        return cls(model, config, normalizations, image_encoder, text_encoder,
                   steps=steps, seed=seed, checkpoint=checkpoint, weight_variant=weights, cfg_scale=cfg_scale,
                   text_head=head)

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

    @property
    def vqa_metadata(self):
        from juice.model.export import QA_PRECISION

        aligned = self.language_protocol == "pre"
        precision = QA_PRECISION[self.config.image_space] if aligned else "bf16"
        return {
            "protocol": "juice_pre_joint_qa_v1" if aligned else "uflow_separate_question_answer_v1",
            "answer_start": "question_prefix" if aligned else 0,
            "answer_window": self.config.qa_answer_window, "text_canvas": self.config.text_canvas,
            "cfg_scale": self.cfg_scale, "precision": precision if self.device.type == "cuda" else "fp32",
        }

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
                    pixel = torch.from_numpy(np.array(processed, copy=True)).permute(2, 0, 1).float() / 255
                    pixels.append(pixel * 2 - 1 if self.language_protocol == "pre" else pixel)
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

    def trajectory_images(self, examples, source=None):
        layout = self.camera_layout
        if source is not None:
            layout = source_camera_contract(self.metadata, source)[0]
        if layout == T_MOSAIC:
            if not examples or any("images_by_camera" not in example or "image" in example for example in examples):
                raise ValueError("t_mosaic_3view requires images_by_camera with named RGB slots")
            return [t_mosaic(example["images_by_camera"]) for example in examples]
        if not examples or any(len(example.get("image", [])) != 1 for example in examples):
            raise ValueError("uflow policy requires a single main-camera image per example")
        return [example["image"][0] for example in examples]

    def _encode_eef8_state(self, examples, native, contract):
        states, masks = [], []
        width = self.model.cfg.state_dim
        for example in examples:
            state = torch.as_tensor(example["state"], dtype=torch.float32, device=self.device)
            mask = torch.as_tensor(example.get("state_mask", torch.ones_like(state, dtype=torch.bool)),
                                   dtype=torch.bool, device=self.device)
            if state.ndim != 1 or state.numel() not in (native, width) or mask.shape != state.shape:
                raise ValueError("EEF8 observed state and state_mask must match native or model state width")
            states.append(state[:native])
            masks.append(mask[:native])
        mask = torch.stack(masks)
        normalized = normalize_action(torch.stack(states), mask, contract)
        return pad_actions(normalized, width), pad_actions(mask, width)

    @torch.inference_mode()
    def predict_action(self, examples, unnorm_key=None, num_ddim_steps=None, do_sample=False, use_ddim=True,
                       generator=None):
        if not self.model.cfg.action_dim:
            raise ValueError("this Vision/Language checkpoint has no action branch")
        steps = self.steps if num_ddim_steps is None else num_ddim_steps
        if type(steps) is not int or steps <= 0:
            raise ValueError("inference steps must be a positive integer")
        if do_sample or use_ddim is not True:
            raise ValueError("only the configured Euler sampler is supported; legacy DDIM field selects step count")
        source = unnorm_key or self.metadata["default_unnorm_key"]
        if source not in self.normalizations:
            raise ValueError("select an explicit unnorm_key from checkpoint normalization contracts")
        native = normalization_parameters(self.normalizations[source])[1].numel()
        encoded = self._encode(self.trajectory_images(examples, source),
                               [example["lang"] for example in examples], domain="trajectory", native_dim=native)
        if self.eef8_slot_mask:
            encoded["action_dim_mask"] = eef8_slot_mask(encoded["action_native_dims"], encoded["valid"]["A"])
        if self.model.cfg.state_dim:
            contract = self.normalizations[source].get("state_normalization")
            if self.eef8_slot_mask:
                encoded["state"], encoded["state_mask"] = self._encode_eef8_state(examples, native, contract)
            else:
                state_semantics = contract.get("semantics") if contract else None
                if not (state_semantics == "actual_observed_state_at_t_not_master_or_command"
                        or (source == "robotwin2_clean_2500"
                            and state_semantics == "source_observation_state_at_t_physical_provenance_unknown")):
                    raise ValueError("state-enabled checkpoint requires its observed-state normalization contract")
                state = torch.as_tensor(np.asarray([example["state"] for example in examples]), dtype=torch.float32,
                                        device=self.device)
                if state.ndim != 2 or state.shape[1] != self.model.cfg.state_dim:
                    raise ValueError("observed state shape disagrees with checkpoint")
                mask = torch.ones_like(state, dtype=torch.bool)
                encoded["state"] = normalize_action(state, mask, contract)
                encoded["state_mask"] = mask
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            result = sample_vla(self.model, encoded, task="action_policy", steps=steps,
                                generator=self.generator if generator is None else generator,
                                noise_scales={"V": self.config.noise_scale, "L": self.config.text_noise_scale,
                                              "A": self.config.action_noise_scale},
                                action_prediction_target=self.action_prediction_target)
        normalized = (torch.stack(result["A_native"]) if self.eef8_slot_mask else result["A"][..., :native]).float()
        return {"actions": denormalize_action(normalized, self.normalizations[source]).cpu().numpy()}

    @torch.inference_mode()
    def answer(self, images, questions, *, diagnostics=None, question_seeds=None, eval_text_canvas=None):
        if self.text_head is None:
            raise ValueError("VQA requires a trained compatible text head; T5 encoder states are not token answers")
        if self.model.cfg.action_dim and list(TASKS).index("vqa_answer") >= self.model.cfg.num_objectives:
            raise ValueError("checkpoint has no VQA objective slot")
        if self.language_protocol == "pre":
            from juice.model.export import QA_PRECISION
            from juice.model.pipeline import HEAD_CHUNK, JuicePipeline, precision
            from juice.model.representations import load_image

            pipe = JuicePipeline.from_components(
                self.model, self.image_encoder, self.text_encoder, self.text_head,
                flow={name: getattr(self.config, name) for name in
                      ("t_shift", "text_t_shift", "noise_scale", "text_noise_scale")},
                defaults={"answer": {"steps": self.steps, "cfg_scale": self.cfg_scale,
                                     "answer_window": self.config.qa_answer_window,
                                     "precision": QA_PRECISION[self.config.image_space]}})
            prefixes = [pipe.question_ids(question) for question in questions]
            pixels = torch.stack([load_image(image, self.config.image_size) for image in images])
            generator = (torch.Generator().manual_seed(self.generator.initial_seed()) if question_seeds is None else
                         [torch.Generator().manual_seed(seed) for seed in question_seeds])
            states = pipe.answer_states(pixels, prefixes, generator, eval_text_canvas=eval_text_canvas)
            if diagnostics is None:
                return pipe.read_answers(states, [len(prefix) for prefix in prefixes])
            answers = []
            with precision(QA_PRECISION[self.config.image_space]):
                for start in range(0, len(states), HEAD_CHUNK):
                    chunk = states[start:start + HEAD_CHUNK].to(torch.float16)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        logits = self.text_head(chunk).float()
                    answers.extend(decode_text_states(
                        chunk, logits, self.text_encoder, self.config.qa_answer_window, diagnostics,
                        spans=[len(prefix) for prefix in prefixes[start:start + HEAD_CHUNK]]))
            return answers
        if eval_text_canvas is not None:
            raise ValueError("eval_text_canvas is only supported by joint-QA")
        encoded = self._encode(images, questions, domain="vqa")
        generator = (self.generator if question_seeds is None else
                     [torch.Generator(device=self.device).manual_seed(seed) for seed in question_seeds])
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            sampled = sample_vla(self.model, encoded, task="vqa_answer", steps=self.steps, generator=generator,
                                 noise_scales={"V": self.config.noise_scale, "L": self.config.text_noise_scale,
                                               "A": self.config.action_noise_scale})
            logits = self.text_head(sampled["L"])
        return decode_text_states(sampled["L"], logits, self.text_encoder,
                                  self.config.qa_answer_window, diagnostics)
