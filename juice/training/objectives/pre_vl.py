"""Original JUICE V/L preparation and objective inside action-enabled training."""

import torch

from juice.model.representations import TextBatch
from juice.tasks.planning import answer_span
from juice.training.objectives.loss import joint_flow_loss
from juice.dataloader.trajectory.loader import (
    encode_prepared_trajectory_batch, prepare_task_tokens, prepare_trajectory_batch, stack_trajectory_pixels,
)
from juice.training.objectives.vla import CAPTION_TASKS, TASKS


def image_text_tokens(items, cfg, tokenizer):
    captions, spans = [], []
    for item in items:
        if item["task"] == "vqa_answer":
            span = answer_span(tokenizer, item["condition"]["instruction"], item["target"]["language_plan"])
            if span is None or span["n_content_tokens"] + 1 > cfg.text_canvas:
                raise ValueError("QA needs a strict question prefix and content + EOS within text_canvas")
            if span["answer_tok_end"] - span["answer_tok_start"] + 1 > cfg.qa_answer_window:
                raise ValueError("QA content + EOS exceeds qa_answer_window")
            captions.append(span["caption"])
            spans.append(span["answer_tok_start"])
        else:
            captions.append(item["target"]["language_plan"])
            spans.append(-1)
    tokens = tokenizer(captions, max_length=cfg.text_canvas, padding="max_length",
                       truncation=True, return_tensors="pt")
    text = TextBatch.from_ids(tokens["input_ids"], tokens["attention_mask"])
    return {"text_batch": text, "spans": torch.tensor(spans)}


class ImageTextCollator:
    def __init__(self, cfg, tokenizer):
        self.cfg, self.tokenizer = cfg, tokenizer

    def __call__(self, items):
        tokenize = image_text_tokens if self.cfg.language_protocol == "pre" else prepare_task_tokens
        return {"items": items, "tokens": tokenize(items, self.cfg, self.tokenizer)}


def finish_trajectory_batch(prepared, cfg):
    signed = cfg.language_protocol == "pre"
    if "current_views" in prepared:
        prepared = dict(prepared)
        prepared["current_pixels"] = stack_trajectory_pixels(prepared.pop("current_views"))
        future_views = prepared.pop("future_views")
        prepared["future_pixels"] = stack_trajectory_pixels(future_views) if future_views else None
        prepared["signed_pixels"] = signed
    if signed:
        for key in ("current_pixels", "future_pixels"):
            pixels = prepared[key]
            if pixels is not None and pixels.dtype != torch.uint8:
                pixels.mul_(2).sub_(1)
    return prepared


def prepare_batch(items, cfg, tokenizer, tokens=None, *, defer_pixels=False):
    image_text = cfg.language_protocol == "pre" and all(item["task"] in ("vqa_answer", *CAPTION_TASKS) for item in items)
    if image_text:
        tokens = image_text_tokens(items, cfg, tokenizer) if tokens is None else tokens
        return {
            "image_text": True,
            "encoded": {"task_ids": torch.tensor([list(TASKS).index(item["task"]) for item in items])},
            "pixel_values": torch.stack([item["condition"]["vision"][0] for item in items]),
            "text_batch": tokens["text_batch"], "spans": tokens["spans"],
            "has_qa": bool((tokens["spans"] >= 1).any()),
        }
    return finish_trajectory_batch(
        prepare_trajectory_batch(items, cfg, tokenizer, tokens=tokens, defer_pixels=defer_pixels), cfg)


def encode_batch(prepared, device, image_encoder, text_encoder, *,
                 non_blocking=False, merge_vision=False, merge_text=False):
    if prepared.get("image_text", False):
        from juice.training.engine import encode_micro_batch

        encoded = encode_micro_batch(
            {"pixel_values": prepared["pixel_values"], "input_ids": prepared["text_batch"].ids,
             "attention_mask": prepared["text_batch"].valid, "answer_tok_start": prepared["spans"]},
            device, image_encoder, text_encoder, False,
            non_blocking=non_blocking, merge_text=merge_text, has_qa=prepared["has_qa"])
        return {"image_text": True, **encoded}
    return encode_prepared_trajectory_batch(
        prepared, device, image_encoder, text_encoder,
        non_blocking=non_blocking, merge_vision=merge_vision, merge_text=merge_text)


def image_text_loss(model, enc, cfg):
    loss, details = joint_flow_loss(
        model, enc["img"], enc["txt"], enc["text"], cfg, enc["spans"], enc["qa_cond"],
        model_kwargs={"image_text": True}, diagnostics=True)
    row_keys = {f"rows_{task}" for task in cfg.vla_tasks}
    metrics = {name: value for name, value in details.items()
               if name.startswith(("diag_", "active_")) or name in row_keys}
    metrics.update(loss=loss.detach(), loss_V=details["loss_img"], loss_L=details["loss_txt"],
                   loss_A=loss.detach().new_zeros(()))
    for modality, scale in zip("VLA", (cfg.lambda_img, cfg.lambda_txt, cfg.lambda_action)):
        metrics[f"weighted_loss_{modality}"] = scale * metrics[f"loss_{modality}"]
    return loss, metrics
