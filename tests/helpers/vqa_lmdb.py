"""Small canonical image-count LMDB inputs owned by a test's temporary root."""

import hashlib
import io
import json

from PIL import Image

from scripts.data.vqa.normalization import digest
from juice.dataloader.common.lmdb_writer import Writer


class ImageTextFixture:
    def __init__(self, root):
        self.root = root

    def shard(self, name, family, rows, *, colors=("red",), subset="train"):
        directory = self.root / name / "train"
        buffers = []
        for color in colors:
            buffer = io.BytesIO()
            Image.new("RGB", (48, 16), color).save(buffer, "PNG")
            buffers.append(buffer.getvalue())
        hashes = [hashlib.sha256(buffer).hexdigest() for buffer in buffers]
        uuid = digest(hashes)
        cameras = ["image"] if len(colors) == 1 else [f"reference_{index:03d}" for index in range(len(colors))]
        pairs = []
        for row in rows:
            pair = ((row["question"] + "\nOptions:\n" + "\n".join(row["answers"]), row["correct_answer"])
                    if family == "sat" else (row["question"], row["answers"][0]))
            if pair not in pairs:
                pairs.append(pair)
        writer = Writer(directory)
        try:
            writer.put("index", "0", {"uuid": uuid, "num_steps": 1, "task_name": family, "source_split": "train"})
            writer.put("labels", f"{uuid}/question_answer", [(0, pairs)])
            writer.put("meta", f"{uuid}/camera_names", cameras)
            writer.put("meta", f"{uuid}/source_metadata", {
                "reference_order": list(range(len(colors))), "image_sha256": hashes,
                "image_shapes": [[16, 48, 3]] * len(colors),
                "records": [{"id": str(index), "metadata": row} for index, row in enumerate(rows)]})
            for camera, buffer in zip(cameras, buffers):
                writer.put("image", f"{uuid}/{camera}/0", buffer)
            writer.commit()
        finally:
            writer.close()
        marker = {"status": "complete", "format": "grouped_image_vqa_v2", "dataset": family,
                  "sample_kind": "vqa", "split": "train", "usage": "not_selected", "images": 1,
                  "questions": len(pairs), "inputs": [{"split": subset}],
                  "files": {f"{component}/data.mdb": {"bytes": (directory / component / "data.mdb").stat().st_size}
                            for component in ("index", "labels", "meta", "image")}}
        (directory / "COMPLETED.json").write_text(json.dumps(marker))
        spec = {"adapter": "lmdb_vqa", "source": family, "root": str(directory.parent),
                "split": "train", "usage": "not_selected", "format": marker["format"],
                "image_policy": "reference_grid"}
        return {"spec": spec, "kind": "vqa", "subset": subset, "images": 1, "pairs": len(pairs)}
