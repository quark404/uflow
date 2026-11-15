"""Pack image+caption pairs into a JUICE Base WebDataset.

The Base trainer (`action_dim == 0`) reads WebDataset shards, not the `.pt` VLA
feature cache. Each sample has one image member (`jpg`, `jpeg`, `png`, `webp`, or
`bmp`) and one `txt` caption member. No `json` sidecar is required for plain
caption rows.

Two input modes:

1. JSON Lines, one row per image:

   {"image": "relative/path.jpg", "caption": "a red bicycle next to a blue door"}

   python -m scripts.data.vqa.packing.pack_base_vl --jsonl data/base_vl.jsonl --out data/wds/base_vl

2. Image folder plus adjacent caption files:

   data/images/a.jpg
   data/images/a.txt

   python -m scripts.data.vqa.packing.pack_base_vl --images-dir data/images --out data/wds/base_vl

Use --manifest to write a training manifest file directly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.data.common import empty_out_dir, write_summary
from scripts.data.shards import ShardWriter, png_bytes

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_member(path: Path, data: bytes) -> tuple[str, bytes]:
    """Return (WebDataset suffix, image bytes) for one input image."""
    suffix = path.suffix.lower()
    if suffix == ".jpeg":
        suffix = ".jpg"
    if suffix in IMAGE_SUFFIXES:
        return suffix.lstrip("."), data
    from PIL import Image
    import io

    image = Image.open(io.BytesIO(data)).convert("RGB")
    return "png", png_bytes(image)


def iter_rows(args):
    if args.jsonl:
        jsonl = Path(args.jsonl)
        root = Path(args.images_root) if args.images_root else jsonl.parent
        for index, line in enumerate(jsonl.open(encoding="utf-8"), start=1):
            row = json.loads(line)
            caption = str(row.get("caption", "")).strip()
            if not caption:
                continue
            path = Path(row["image"])
            if not path.is_absolute():
                path = root / path
            yield index, path, caption
    elif args.images_dir:
        root = Path(args.images_dir)
        image_paths = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        for path in image_paths:
            caption_path = path.with_suffix(args.caption_suffix)
            if not caption_path.is_file():
                continue
            yield path.stem, path, caption_path.read_text(encoding="utf-8")
    else:
        raise SystemExit("give --jsonl or --images-dir")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsonl", default=None, help="JSON Lines with image/caption pairs")
    ap.add_argument("--images-root", default=None, help="root for relative --jsonl image paths")
    ap.add_argument("--images-dir", default=None, help="folder of images plus sidecar captions")
    ap.add_argument("--caption-suffix", default=".txt", help="caption suffix for --images-dir mode")
    ap.add_argument("--out", required=True, help="output WebDataset folder")
    ap.add_argument("--manifest", default=None, help="optional manifest output path")
    ap.add_argument("--samples-per-tar", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many rows (0 = all)")
    args = ap.parse_args(argv)

    out_dir = empty_out_dir(args.out)
    writer = ShardWriter(out_dir, "base_vl", args.samples_per_tar)
    counts = {"rows_seen": 0, "rows_packed": 0, "missing_image": 0}
    for key, image_path, caption in iter_rows(args):
        counts["rows_seen"] += 1
        if args.limit and counts["rows_packed"] >= args.limit:
            break
        if not image_path.is_file():
            counts["missing_image"] += 1
            continue
        data = image_path.read_bytes()
        suffix, image_bytes = image_member(image_path, data)
        writer.write(str(key).replace("/", "_"), {
            suffix: image_bytes,
            "txt": (caption.strip() + "\n").encode("utf-8"),
        })
        counts["rows_packed"] += 1

    tars = [str(p.resolve()) for p in writer.close()]
    summary = {"counts": counts, "total_packed": counts["rows_packed"], "tars": len(tars)}
    write_summary(out_dir, summary)
    if args.manifest:
        manifest = Path(args.manifest)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("\n".join(tars) + "\n", encoding="utf-8")
        print(f"wrote manifest {manifest}", flush=True)


if __name__ == "__main__":
    main()
