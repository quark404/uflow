"""Read immutable image-text collection manifests without scanning sample records."""

import hashlib
import json
from pathlib import Path

from juice.dataloader.vqa.adapters.lmdb_vqa import COMPONENTS, checked_sources
from juice.dataloader.vqa.catalog import source_path


def collection_members(spec):
    if "collection" not in spec:
        _, _, members = checked_sources(spec)
        return [(directory, child, marker["images"], marker["questions"], None)
                for directory, child, marker in members]
    root = Path(spec["root"]).resolve(strict=True)
    path = source_path(root, spec["collection"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("LMDB collection escapes the registered root")
    payload = path.read_bytes()
    expected_hash = spec.get("collection_sha256")
    if not expected_hash or hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError("streaming LMDB collection requires its matching frozen SHA256")
    collection = json.loads(payload)
    family = collection.get("families", {}).get(spec.get("source"))
    if collection.get("format") != "canonical_image_text_lmdb_v1" or not isinstance(family, dict):
        raise ValueError("invalid or mismatched LMDB collection")
    if spec.get("split") != "train" or spec.get("usage") != "train" or spec.get("training_approved") is not True:
        raise ValueError("streaming collection requires explicit train approval")
    if spec.get("image_policy", "single") != "single":
        raise ValueError("streaming collection requires single-image samples")
    kind = {"lmdb_caption": "caption", "lmdb_vqa": "vqa"}.get(spec.get("adapter"))
    if kind is None:
        raise ValueError("unsupported streaming LMDB adapter")
    entries = family.get("members")
    if not isinstance(entries, list):
        raise ValueError("invalid LMDB collection members")
    members, identities = [], set()
    for member in entries:
        if not isinstance(member, dict) or not isinstance(member.get("spec"), dict):
            raise ValueError("invalid LMDB collection member")
        child = member["spec"]
        if member.get("kind") != kind or child.get("split") != "train":
            continue
        if (child.get("adapter") != spec["adapter"] or child.get("format") != spec["format"]
                or "collection" in child
                or child.get("usage") in {"review_only", "evaluation_only"}):
            raise ValueError("collection member differs from approved source")
        location = child.get("root")
        if not isinstance(location, str) or not Path(location).is_absolute():
            raise ValueError("collection member root must be absolute")
        if spec.get("media_group") is not None and spec["media_group"] not in Path(location).parts:
            continue
        images, pairs = member.get("images"), member.get("pairs")
        marker_hash = member.get("marker_sha256")
        if (type(images) is not int or images <= 0 or type(pairs) is not int or pairs <= 0
                or not isinstance(marker_hash, str) or len(marker_hash) != 64):
            raise ValueError("collection member needs counts and a marker SHA256")
        identity = (location, child["split"])
        if identity in identities:
            raise ValueError("duplicate collection member")
        identities.add(identity)
        child = dict(child, usage="train", image_policy="single", training_approved=True,
                     english_only=spec.get("english_only") is True)
        if kind == "caption":
            child["caption_overflow"] = spec.get("caption_overflow", "reject")
        members.append((Path(location) / "train", child, images, pairs, marker_hash))
    if not members:
        raise ValueError("empty LMDB collection")
    return members


def verify_member(member):
    directory, spec, images, pairs, marker_hash = member
    actual, marker, nested = checked_sources(spec)
    if len(nested) != 1 or actual != directory.resolve() or (marker["images"], marker["questions"]) != (images, pairs):
        raise ValueError(f"{directory}: member identity or counts differ from collection")
    if directory.is_relative_to("/horizon-bucket"):
        bucket = Path(*directory.parts[:3])
        for path in (actual, *(actual / component / "data.mdb" for component in COMPONENTS)):
            if not path.resolve().is_relative_to(bucket):
                raise ValueError(f"{directory}: LMDB member escapes its input bucket")
    if marker_hash and hashlib.sha256((actual / "COMPLETED.json").read_bytes()).hexdigest() != marker_hash:
        raise ValueError(f"{directory}: completion marker differs from collection")
    return actual
