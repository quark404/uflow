"""Fit bounded, manifest-pinned EEF statistics without touching source data."""

import hashlib
import json
from pathlib import Path

import numpy as np

from juice.dataloader.trajectory.piper.eef import EEF_FIELDS, eef_semantics
from juice.dataloader.trajectory.piper.fk import validate_conversion


def parse_eef_train_manifest(manifest):
    if (not isinstance(manifest, dict) or set(manifest) != {"version", "split", "episodes"}
            or manifest["version"] != 1 or manifest["split"] != "train"
            or not isinstance(manifest["episodes"], list) or not manifest["episodes"]):
        raise ValueError("EEF statistics require a nonempty version-1 train manifest")
    expected, physical = set(), set()
    for item in manifest["episodes"]:
        if (not isinstance(item, dict) or set(item) != {"source", "pack", "uuid"}
                or any(not isinstance(item[k], str) or not item[k] for k in item)
                or not Path(item["pack"]).is_absolute()):
            raise ValueError("manifest entries require source, absolute pack and uuid")
        pack = str(Path(item["pack"]).resolve())
        identity = (item["source"], pack, item["uuid"])
        if identity in expected or (pack, item["uuid"]) in physical:
            raise ValueError("duplicate manifest episode or physical pack/uuid")
        expected.add(identity)
        physical.add((pack, item["uuid"]))
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                                             separators=(",", ":")).encode()).hexdigest()
    return expected, manifest_hash


def fit_eef_normalization(episodes, manifest, max_frames_per_episode=64):
    """Fit shared XYZ quantiles on the exact train manifest; return per-source contracts.

    Callers must establish physical calibration, deduplication and session-level split
    isolation before invoking this function. The split label alone cannot prove them.
    """
    expected, manifest_hash = parse_eef_train_manifest(manifest)
    if type(max_frames_per_episode) is not int or not 1 <= max_frames_per_episode <= 1024:
        raise ValueError("max_frames_per_episode must be between 1 and 1024")
    if len(expected) * max_frames_per_episode > 2_000_000:
        raise ValueError("statistics sample budget exceeds two million frames")
    seen, conversions, samples, counts = set(), {}, [], {}
    shared_semantics = None
    for episode in episodes:
        episode.validate()
        ref = episode.ref
        identity = (ref.source, str(Path(ref.path).resolve()), ref.uuid)
        if ref.split != "train" or identity not in expected or identity in seen:
            raise ValueError("episodes must match the train manifest exactly, without duplicates")
        seen.add(identity)
        conversion = episode.metadata.get("action_conversion")
        if not isinstance(conversion, dict) or tuple(episode.action_fields) != EEF_FIELDS:
            raise ValueError("statistics require converted 14D EEF episodes with conversion provenance")
        validate_conversion(conversion, episode.metadata.get("family"), ref.source,
                            episode.metadata.get("setting_type"))
        if episode.action_semantics != eef_semantics(conversion):
            raise ValueError("EEF semantics disagree with conversion provenance")
        if shared_semantics is None:
            shared_semantics = episode.action_semantics
        if episode.action_semantics != shared_semantics:
            raise ValueError("shared statistics require the same frame and gripper semantics")
        if ref.source in conversions and conversions[ref.source] != conversion:
            raise ValueError("conversion contract changed within a source")
        conversions[ref.source] = conversion
        rows = episode.action_valid.all(axis=1)
        if not rows.any():
            raise ValueError("episode contains no valid EEF frames")
        valid = episode.action_targets[rows]
        if (not np.isfinite(valid).all() or np.any((valid[:, [6, 13]] < 0) | (valid[:, [6, 13]] > 1))
                or np.any(np.linalg.norm(valid[:, 3:6], axis=1) > np.pi + 1e-5)
                or np.any(np.linalg.norm(valid[:, 10:13], axis=1) > np.pi + 1e-5)):
            raise ValueError("valid EEF frame violates finite, gripper or principal-rotvec range")
        indices = np.linspace(0, len(valid) - 1, min(len(valid), max_frames_per_episode), dtype=int)
        samples.append(valid[indices][:, [0, 1, 2, 7, 8, 9]].astype(np.float64))
        counts[ref.source] = counts.get(ref.source, 0) + len(indices)
    if seen != expected:
        raise ValueError("episodes do not cover the exact train manifest")
    q01, q99 = np.quantile(np.concatenate(samples), [0.01, 0.99], axis=0)
    if np.any(q99 <= q01):
        raise ValueError("XYZ quantile span must be positive in every arm and axis")
    scale, shift = np.ones(14), np.zeros(14)
    xyz = [0, 1, 2, 7, 8, 9]
    scale[xyz], shift[xyz] = (q99 - q01) / 2, (q99 + q01) / 2
    scale[[3, 4, 5, 10, 11, 12]] = np.pi
    scale[[6, 13]] = shift[[6, 13]] = 0.5
    return {name: {"mode": "hwm_affine", "fields": list(EEF_FIELDS), "semantics": shared_semantics,
                   "scale": scale.tolist(), "shift": shift.tolist(),
                   "provenance": {"method": "eef_train_xyz_q01_q99_rotvec_pi_gripper_v1",
                                  "formula": "(action - shift) / scale; no clipping",
                                  "manifest_sha256": manifest_hash,
                                  "sampling": "evenly spaced valid frames up to cap per episode",
                                  "max_frames_per_episode": max_frames_per_episode,
                                  "sampled_frames_by_source": counts.copy(),
                                  "action_conversion": conversion}}
            for name, conversion in conversions.items()}
