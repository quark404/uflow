"""Summarize a frozen image/text collection without reading media or training data."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from data.image_text_lmdb.audit import positive_integer
from data.image_text_lmdb.io_budget import ByteLimiter
from data.image_text_lmdb.plan import ALLOWED_ROOT


MAX_INDEX_BYTES = 256 << 20


def canonical_within(path, base, *, exists):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("paths must be absolute")
    resolved = path.resolve(strict=exists)
    if path != resolved or not resolved.is_relative_to(base):
        raise ValueError("paths must be canonical and inside the allowed JFS root")
    return resolved


def index_snapshot(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def read_index(path, limiter, *, max_bytes=MAX_INDEX_BYTES):
    before = index_snapshot(path)
    if not 0 < before[0] <= max_bytes:
        raise ValueError("review index size is empty or exceeds the limit")
    chunks = []
    total = 0
    with path.open("rb") as source:
        while True:
            chunk = source.read(64 << 10)
            if not chunk:
                break
            total += len(chunk)
            if total > before[0]:
                raise ValueError("review index changed while reading")
            if total > max_bytes:
                raise ValueError("review index exceeds the size limit")
            limiter.account(len(chunk))
            chunks.append(chunk)
    if total != before[0] or index_snapshot(path) != before:
        raise ValueError("review index changed while reading")
    return b"".join(chunks), before


def summarize(collection, *, max_members=20_000):
    families = collection.get("families")
    if (collection.get("format") != "canonical_image_text_lmdb_v1" or collection.get("training_ready") is not False
            or not isinstance(collection.get("updated_at"), str) or not isinstance(collection.get("state"), str)
            or not isinstance(families, dict) or not families or max_members < 1):
        raise ValueError("incompatible collection or member limit")
    grouped, totals, seen = defaultdict(Counter), defaultdict(Counter), set()
    member_count = 0
    for family, detail in sorted(families.items()):
        if (not isinstance(family, str) or not family or not isinstance(detail, dict)
                or not isinstance(detail.get("members"), list) or not isinstance(detail.get("counts"), dict)):
            raise ValueError("invalid family")
        family_counts = Counter()
        for member in detail["members"]:
            if not isinstance(member, dict) or not isinstance(member.get("spec"), dict):
                raise ValueError("invalid collection member")
            spec, kind = member["spec"], member.get("kind")
            split, usage, root = spec.get("split"), spec.get("usage"), spec.get("root")
            reused, images, pairs = member.get("reused", False), member.get("images"), member.get("pairs")
            if (kind not in {"vqa", "caption"} or spec.get("adapter") != f"lmdb_{kind}"
                    or not isinstance(split, str) or not split or not isinstance(root, str) or not root
                    or not isinstance(spec.get("source"), str) or not spec["source"]
                    or usage not in {"train", "not_selected", "review_only", "evaluation_only"}
                    or type(reused) is not bool or type(images) is not int or images < 1
                    or type(pairs) is not int or pairs < 0):
                raise ValueError("invalid collection member identity, usage or counts")
            identity = (root, split, kind)
            if identity in seen:
                raise ValueError("duplicate collection member")
            seen.add(identity)
            member_count += 1
            if member_count > max_members:
                raise ValueError("collection member limit exceeded")
            family_counts[f"{kind}_{split}_pairs"] += pairs
            for counts in (grouped[(family, kind, split, usage, reused)], totals[(kind, split, usage, reused)]):
                counts["members"] += 1
                counts["image_groups"] += images
                counts["pairs"] += pairs
        if dict(family_counts) != detail["counts"]:
            raise ValueError(f"family pair counts differ: {family}")
    if not member_count:
        raise ValueError("collection contains no completed members")
    family_rows = [{"family": family, "kind": kind, "split": split, "usage": usage, "reused": reused, **counts}
                   for (family, kind, split, usage, reused), counts in sorted(grouped.items())]
    total_rows = [{"kind": kind, "split": split, "usage": usage, "reused": reused, **counts}
                  for (kind, split, usage, reused), counts in sorted(totals.items())]
    return {"format": "image_text_collection_inventory_v1", "usage": "review_only", "training_ready": False,
            "collection_updated_at": collection["updated_at"], "collection_state": collection["state"],
            "member_count": member_count, "totals": total_rows, "families": family_rows,
            "scope": "Counts are sums of completed members recorded in one collection snapshot, not deduplicated "
                     "images or eligible training examples. Marker files, media, licenses, text filtering, "
                     "evaluation isolation and current conversion progress are not independently checked."}


def audit(path, expected_sha256, *, allowed_root=ALLOWED_ROOT, bytes_per_second=512 * 1024, max_members=20_000):
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("invalid expected SHA-256")
    path = canonical_within(path, Path(allowed_root).resolve(strict=True), exists=True)
    limiter = ByteLimiter(bytes_per_second)
    payload, snapshot = read_index(path, limiter)
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("collection snapshot SHA-256 differs")
    result = summarize(json.loads(payload), max_members=max_members)
    if index_snapshot(path) != snapshot:
        raise ValueError("collection snapshot changed during inventory")
    result.update({"collection": {"path": str(path), "sha256": expected_sha256, "bytes": len(payload)},
                   "target_bytes_per_second": bytes_per_second,
                   "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--kib-per-second", type=positive_integer, default=512)
    parser.add_argument("--max-members", type=positive_integer, default=20_000)
    args = parser.parse_args(argv)
    print(json.dumps(audit(args.collection, args.expected_sha256, bytes_per_second=args.kib_per_second * 1024,
                           max_members=args.max_members), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
