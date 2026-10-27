"""Read original image paths; normalize to the same tensors as WebDataset."""

from __future__ import annotations

import json
import random

import torch
from PIL import Image
from torch.utils.data import IterableDataset

from juice.data.catalog import load_image_captions
from juice.train.data import ImageTextProcessor


class ImageCaptionStream(IterableDataset):
    def __init__(self, cfg, rank: int, world_size: int, tokenizer, resume_key: int = 0):
        if not 0 <= rank < world_size:
            raise ValueError("rank must be within world_size")
        self.cfg, self.rank, self.world_size = cfg, rank, world_size
        self.records, self.summaries = load_image_captions(cfg)
        self.processor = ImageTextProcessor(cfg, tokenizer)
        self.stream_seed = int(cfg.seed) + int(resume_key) * 7_368_787
        slots = world_size * max(cfg.num_workers, 1)
        if len(self.records) < slots:
            raise ValueError(f"{len(self.records)} samples < {slots} (rank, worker) slots; use fewer workers")
        if rank == 0:
            print(json.dumps({"direct_datasets": self.summaries}, ensure_ascii=False), flush=True)

    def indices_for_slot(self, worker_id: int, num_workers: int) -> list[int]:
        indices = list(range(len(self.records)))
        random.Random(self.stream_seed).shuffle(indices)
        slot = self.rank * num_workers + worker_id
        return indices[slot::self.world_size * num_workers]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker_id, num_workers = (info.id, info.num_workers) if info is not None else (0, 1)
        own = self.indices_for_slot(worker_id, num_workers)
        if not own:
            raise RuntimeError("no image-caption samples assigned to this worker")
        slot = self.rank * num_workers + worker_id
        cycle = 0
        while True:
            order = list(own)
            random.Random(self.stream_seed + 104_729 * (slot + 1) + cycle * 1_000_003).shuffle(order)
            for index in order:
                record = self.records[index]
                try:
                    with Image.open(record.image) as image:
                        sample = self.processor({"png": image, "txt": record.caption})
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    raise RuntimeError(f"{record.dataset}/{record.source_id}: cannot read {record.image}") from error
                yield sample
            cycle += 1
