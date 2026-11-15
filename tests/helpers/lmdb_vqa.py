"""Writable synthetic VQA LMDBs owned by the caller's temporary directory."""

import hashlib
import io
import json
from pathlib import Path
import pickle

from PIL import Image
import torch

try:
    import lmdb
except ImportError:
    lmdb = None

from juice.training.config import TrainConfig


class Tokenizer:
    def __call__(self, text, add_special_tokens=True, max_length=128, **kwargs):
        tokens = [sum(word.encode()) % 1000 + 2 for word in text.split()]
        if not add_special_tokens:
            return {"input_ids": tokens}
        tokens = tokens[:max_length - 1] + [1]
        mask = [1] * len(tokens) + [0] * (max_length - len(tokens))
        tokens += [0] * (max_length - len(tokens))
        return {"input_ids": torch.tensor([tokens]), "attention_mask": torch.tensor([mask])}



class LMDBVQAFixture:
    def __init__(self, root: Path):
        self.root = root
        self.dataset = self.root / "source"
        self.directory = self.dataset / "train"
        self.spec = {"adapter": "lmdb_vqa", "root": str(self.dataset), "source": "fixture",
                     "split": "train", "usage": "train", "format": "grouped_image_vqa_v2"}
        self.catalog = self.root / "catalog.json"
        self.catalog.write_text(json.dumps({"version": 1, "datasets": {"fixture": self.spec}}))
        self.cfg = TrainConfig(run_name="lmdb-test", dataset_info_path=str(self.catalog),
                               train_datasets=["fixture"], train_dataset_samples=[8],
                               num_workers=0, micro_batch_size=2, image_size=24,
                               text_canvas=128, qa_answer_window=32)
        self.tokenizer = Tokenizer()
        self.buffers = {}
        for color in ("red", "blue"):
            buffer = io.BytesIO()
            Image.new("RGB", (48, 16), color).save(buffer, "PNG")
            self.buffers[color] = buffer.getvalue()
        for index in range(12):
            uuid = f"fixture:train:{index}"
            self.put("index", str(index), {"uuid": uuid, "num_steps": 1,
                                          "source_split": "train", "task_name": "fixture"})
            self.put("labels", f"{uuid}/question_answer", [(0, [(f"Color {index}?", "red"), (f"Number {index}?", "two")])])
            self.put("meta", f"{uuid}/camera_names", ["image"])
            self.put("image", f"{uuid}/image/0", self.buffers["red"])
        self.write_marker()


    def put(self, component, key, value):
        directory = self.directory / component
        directory.mkdir(parents=True, exist_ok=True)
        with lmdb.open(str(directory), map_size=4 * 1024 * 1024) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(key.encode(), pickle.dumps(value, protocol=4))

    def write_marker(self, **updates):
        files = {f"{component}/data.mdb": {"bytes": (self.directory / component / "data.mdb").stat().st_size}
                 for component in ("index", "meta", "image", "labels")}
        marker = {"status": "complete", "format": "grouped_image_vqa_v2", "dataset": "fixture",
                  "split": "train", "images": 12, "questions": 24, "files": files, **updates}
        (self.directory / "COMPLETED.json").write_text(json.dumps(marker))

    def snapshot(self):
        return {str(path): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in self.dataset.rglob("*") if path.is_file()}
