"""Frozen JUICE-Base language-loss reference on random V0 training pairs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import yaml

from juice.dataloader.vqa.adapters.lmdb_vqa import episode_records
from juice.dataloader.common.preparation import collective_preparation
from juice.dataloader.common.shard_catalog import verify_member
from juice.utils.distributed import init_process_group
from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.representations import TEXT_LATENT_STD, T5TextEncoder, build_image_encoder, load_tokenizer
from juice.training.objectives.loss import joint_flow_loss
from juice.training.objectives.pre_vl import ImageTextCollator, encode_batch, prepare_batch
from juice.dataloader.vqa.streaming import StreamingImageText


HERE = Path(__file__).resolve().parent
METRICS = (
    "loss_txt", "loss_txt_flow", "loss_txt_qa_tail",
    "diag_sum_loss_target_L", "diag_count_loss_target_L",
    "diag_sum_loss_txt_qa_tail", "diag_count_loss_txt_qa_tail",
)


def implementation_digest():
    root = Path(__file__).resolve().parents[3]
    paths = sorted((root / "juice").rglob("*.py")) + [
        HERE / "run.py", HERE / "recipe.yaml", root / "deployment/5090/configs/v0_bucket_dataset_info.json"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class RandomTrainingPairs(StreamingImageText):
    def records(self, name, members, slot, slots, reader, rng):
        weights = [member[2] for member in members]
        verified = set()
        while True:
            member = rng.choices(members, weights=weights, k=1)[0]
            directory, spec, images, _, _ = member
            index = rng.randrange(images)
            if (str(directory), index) in self.held_images:
                continue
            if directory not in verified:
                verify_member(member)
                verified.add(directory)
            records = episode_records(name, spec, directory, reader, index, self.tokenizer,
                                      self.cfg, Counter(), allow_mixed_caption=True)
            if records:
                yield rng.choice(records)


def window_microbatches(samples, window_samples, micro, rank, world):
    for start in range(0, samples, window_samples):
        count = min(window_samples, samples - start)
        yield start, count, len(range(rank, count // micro, world))


def loss_totals(metrics, batch_size):
    values = torch.stack([metrics[name].double() for name in METRICS])
    values[:3] *= batch_size
    return torch.cat((values, values.new_tensor([batch_size])))


def language_means(totals, tail_weight):
    values = totals.tolist()
    return {
        "L": values[0] / values[7],
        "L_flow": values[1] / values[7],
        "L_qa_tail": values[2] / values[7],
        "L_token": (values[3] / max(values[4], 1)
                    + tail_weight * values[5] / max(values[6], 1)),
    }


def state_digest(modules):
    digest = hashlib.sha256()
    for label, module in modules.items():
        for name, tensor in module.state_dict().items():
            digest.update(f"{label}.{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def json_write(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


@torch.no_grad()
def run(args):
    from safetensors.torch import load_file
    from torch.utils.tensorboard import SummaryWriter

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    cfg = SimpleNamespace(**yaml.safe_load((HERE / "recipe.yaml").read_text()))
    if args.workers is not None:
        cfg.num_workers = args.workers
    release = json.loads((args.model / "config.json").read_text())
    weights = args.model / "model.safetensors"
    if (args.samples <= 0 or args.window_samples <= 0
            or args.samples % cfg.micro_batch_size or args.window_samples % cfg.micro_batch_size
            or args.output.exists() or cfg.num_workers < 0
            or release["source"]["checkpoint"] != "checkpoint_060000.pt"
            or release["source"]["step"] != 60000 or release["source"]["weights"] != "ema_fast"
            or release["source"]["sha256"] != "c59c41d323a3ea2fe57f18247bcc117525b7d8dc59c137589f0fd81394e78281"
            or weights.stat().st_size != cfg.model_bytes
            or release["architecture"].get("action_dim", 0) != 0
            or release["image_space"] != cfg.image_space
            or release["text_latent_std"] != TEXT_LATENT_STD
            or any(release["flow"][name] != getattr(cfg, name) for name in release["flow"])):
        raise ValueError("use a new output directory, positive micro-aligned sample windows and the pinned JUICE-Base release")
    started = time.monotonic()
    torch.set_num_threads(1)
    if rank == 0:
        print(json.dumps({"event": "language_reference_preparing",
                          "datasets": cfg.train_datasets, "held_out_images": cfg.validation_vqa_samples}),
              flush=True)
    with collective_preparation(rank, world) as preparation:
        tokenizer = preparation.checked(lambda: load_tokenizer(canvas=cfg.text_canvas))
        dataset = RandomTrainingPairs(cfg, rank, world, tokenizer, preparation=preparation)
        roots = [str(directory) for members in dataset.sources.values() for directory, *_ in members]
        if not all(path.startswith(("/horizon-bucket/robot_lab/", "/horizon-bucket/robot_lab2/"))
                   for path in roots):
            raise ValueError("all VQA/caption input shards must be on bucket storage")
        held_hash = hashlib.sha256(json.dumps(sorted(dataset.held_images)).encode()).hexdigest()
        preparation.agree(held_hash)
    loader = DataLoader(
        dataset, batch_size=cfg.micro_batch_size, num_workers=cfg.num_workers,
        collate_fn=ImageTextCollator(cfg, tokenizer), drop_last=True,
        prefetch_factor=cfg.prefetch if cfg.num_workers else None,
        multiprocessing_context="spawn" if cfg.num_workers else None,
        generator=torch.Generator().manual_seed(cfg.seed + rank),
    )
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        init_process_group("nccl")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = MMRiT(MMRiTConfig(**release["architecture"]))
    model.load_state_dict(load_file(str(weights)), strict=True)
    modules = {
        "model": model.to(device).eval().requires_grad_(False),
        "image_encoder": build_image_encoder(cfg.image_space).to(device).eval().requires_grad_(False),
        "text_encoder": T5TextEncoder(canvas=cfg.text_canvas).to(device).eval().requires_grad_(False),
    }
    torch.manual_seed(cfg.seed + 104729 * (rank + 1))
    before = state_digest(modules)
    fingerprints = [None] * world
    if world > 1:
        dist.all_gather_object(fingerprints, before)
    else:
        fingerprints[0] = before
    if len(set(fingerprints)) != 1:
        raise RuntimeError("reference ranks loaded different weights")
    if rank == 0:
        args.output.mkdir(parents=True)
        json_write(args.output / "config.json", {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "recipe": vars(cfg), "release": release, "model": str(args.model),
            "samples": args.samples, "window_samples": args.window_samples, "world_size": world,
            "forward_group_samples": cfg.micro_batch_size * cfg.grad_accum_steps * world,
            "weight_state_sha256": before, "held_images_sha256": held_hash,
            "implementation_sha256": implementation_digest(),
            "excluded_images": len(dataset.held_images),
            "sampling": "equal source weights; uniform images within source; one random eligible pair; with replacement",
            "reduction": "L = mean training microbatch L, including 0.1 QA PAD tail; no lambda_txt/domain factor",
        })
    writer = SummaryWriter(str(args.tensorboard)) if rank == 0 else None
    if rank == 0:
        print(json.dumps({"event": "language_reference_ready", "world_size": world,
                          "samples": args.samples, "window_samples": args.window_samples,
                          "micro": cfg.micro_batch_size, "accum": cfg.grad_accum_steps,
                          "parameters": sum(parameter.numel() for parameter in model.parameters()),
                          "excluded_images": len(dataset.held_images)}), flush=True)
    data = iter(loader)
    cumulative = torch.zeros(8, dtype=torch.float64, device=device)
    cumulative_sources = torch.zeros(len(cfg.train_datasets), dtype=torch.long, device=device)
    records = []
    sample_hash = hashlib.sha256()
    for start, count, microbatches in window_microbatches(
            args.samples, args.window_samples, cfg.micro_batch_size, rank, world):
        totals = torch.zeros_like(cumulative)
        sources = torch.zeros_like(cumulative_sources)
        window_started = time.monotonic()
        for group in range(0, microbatches, cfg.grad_accum_steps):
            for _ in range(min(cfg.grad_accum_steps, microbatches - group)):
                batch = next(data)
                prepared = prepare_batch(batch["items"], cfg, tokenizer, tokens=batch["tokens"])
                encoded = encode_batch(prepared, device, modules["image_encoder"], modules["text_encoder"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, metrics = joint_flow_loss(
                        model, encoded["img"], encoded["txt"], encoded["text"], cfg,
                        encoded["spans"], encoded["qa_cond"], diagnostics=True)
                totals += loss_totals(metrics, len(batch["items"]))
                frequencies = Counter(item["source"] for item in batch["items"])
                sources += torch.tensor([frequencies[name] for name in cfg.train_datasets], device=device)
                for item in batch["items"]:
                    sample_hash.update(json.dumps([item["source"], item["sample_id"]]).encode())
            if rank == 0 and group % (cfg.grad_accum_steps * 8) == 0:
                print(json.dumps({"event": "language_reference_progress", "window_start": start,
                                  "rank0_samples": min(group + cfg.grad_accum_steps, microbatches)
                                  * cfg.micro_batch_size}), flush=True)
        if world > 1:
            dist.all_reduce(totals)
            dist.all_reduce(sources)
        cumulative += totals
        cumulative_sources += sources
        if not torch.isfinite(totals).all() or int(totals[7]) != count:
            raise RuntimeError("nonfinite L loss or incorrect sample accounting")
        if rank == 0:
            record = {"sample_start": start, "sample_end": start + count, "samples": count,
                      **language_means(totals, cfg.qa_window_tail_weight),
                      "cumulative": language_means(cumulative, cfg.qa_window_tail_weight),
                      "L_tokens": float(totals[4]), "L_tail_tokens": float(totals[6]),
                      "source_samples": dict(zip(cfg.train_datasets, sources.tolist())),
                      "seconds": time.monotonic() - window_started}
            with (args.output / "windows.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            for name in ("L", "L_token"):
                writer.add_scalar(f"reference/{name}", record[name], start + count)
                writer.add_scalar(f"reference/cumulative_{name}", record["cumulative"][name], start + count)
            writer.flush()
            print(json.dumps({"event": "language_reference_window", **record}), flush=True)
            records.append(record)
    after = state_digest(modules)
    unchanged = torch.tensor(int(before == after and all(
        not parameter.requires_grad and parameter.grad is None
        for module in modules.values() for parameter in module.parameters())), device=device)
    if world > 1:
        dist.all_reduce(unchanged, op=dist.ReduceOp.MIN)
    if not unchanged.item():
        raise RuntimeError("frozen reference changed weights or created gradients")
    sample_hashes = [None] * world
    if world > 1:
        dist.all_gather_object(sample_hashes, sample_hash.hexdigest())
    else:
        sample_hashes[0] = sample_hash.hexdigest()
    if rank == 0:
        result = {"status": "PASS", "samples": args.samples, "windows": len(records),
                  "micro_batch_size": cfg.micro_batch_size, "grad_accum_steps": cfg.grad_accum_steps,
                  "implementation_sha256": implementation_digest(),
                  **language_means(cumulative, cfg.qa_window_tail_weight),
                  "weights_unchanged": True, "weight_state_sha256_before": before,
                  "weight_state_sha256_after": after,
                  "sample_ids_sha256_per_rank": sample_hashes,
                  "source_samples": dict(zip(cfg.train_datasets, cumulative_sources.tolist())),
                  "elapsed_seconds": time.monotonic() - started}
        json_write(args.output / "result.json", result)
        lines = ["# JUICE-Base 冻结语言 loss 参考", "",
                 "| 样本区间 | L（训练 micro 均值） | L（token 汇总） |",
                 "|---|---:|---:|"]
        lines += [f"| {row['sample_start'] + 1}–{row['sample_end']} | {row['L']:.6f} | {row['L_token']:.6f} |"
                  for row in records]
        lines += ["", f"全局 L：{result['L']:.6f}；权重前后完整 SHA256 一致。",
                  "L 未乘 lambda_txt=0.25，也未乘混合训练中的 VQA/轨迹域占比。"]
        (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
        writer.close()
        print(json.dumps({"event": "language_reference_finished", **result}), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tensorboard", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=40000)
    parser.add_argument("--window-samples", type=int, default=5000)
    parser.add_argument("--workers", type=int)
    run(parser.parse_args())
