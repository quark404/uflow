"""Offline numeric QA and train-only normalization for explicitly described trajectories."""

from dataclasses import dataclass

import numpy as np

from juice.dataloader.trajectory.common.publication import (
    bad_frame_indices, bad_frame_union, bad_frames_digest, usable_frame_mask,
)


PERCENTILES = (0, 0.1, 0.5, 1, 50, 99, 99.5, 99.9, 100)
QUANTILE_NAMES = ("min", "p0.1", "p0.5", "p1", "p50", "p99", "p99.5", "p99.9", "max")


@dataclass(frozen=True)
class EpisodeValues:
    identity: str
    split: str
    length: int
    action: np.ndarray
    state: np.ndarray
    action_first_step_placeholder: bool = False


def describe_channels(values):
    percentiles = np.percentile(values, PERCENTILES, axis=0)
    return {**dict(zip(QUANTILE_NAMES, percentiles.tolist())),
            "mad": np.median(np.abs(values - percentiles[4]), axis=0).tolist()}


def clean_frame_mask(length, bad_frames):
    if any(type(step) is not int or not 0 <= step < length for step in bad_frames):
        raise ValueError("bad_frames must use original in-bounds step indices")
    mask = np.ones(length, dtype=bool)
    mask[list(bad_frames)] = False
    return mask


def fit_channels(values, spec, percentile, version):
    quantiles = [0, percentile, 1, 99, 100 - percentile, 100]
    if isinstance(values, np.memmap):
        minimum, lower, p01, p99, upper, maximum = np.stack(
            [np.percentile(column, quantiles) for column in values.T], axis=1)
        std = [column.std(dtype=np.float64) for column in values.T]
    else:
        minimum, lower, p01, p99, upper, maximum = np.percentile(values, quantiles, axis=0)
        std = values.std(axis=0, dtype=np.float64).tolist()
    rotations = [index for key in ("quaternion", "rotation_6d")
                 for group in spec.get(key, ()) for index in group]
    grippers = [group[0] for group in spec.get("unit_gripper", ())]
    lower[rotations], upper[rotations] = -1, 1
    lower[grippers], upper[grippers] = 0, 1
    constant = upper - lower < 1e-6
    scale, shift = (upper - lower) / 2, (upper + lower) / 2
    scale[constant] = 1
    return {
        "frame_count": len(values), "q_min": lower.tolist(), "q_max": upper.tolist(),
        "min": minimum.tolist(), "max": maximum.tolist(), "p01": p01.tolist(), "p99": p99.tolist(),
        "mean": values.mean(axis=0, dtype=np.float64).tolist(),
        "std": std,
        "constant_channels": np.flatnonzero(constant).tolist(),
        "normalization": {"mode": "hwm_affine", "fields": list(spec["fields"]), "semantics": spec["semantics"],
                          "scale": scale.tolist(), "shift": shift.tolist(),
                          "provenance": {"method": "train_robust_minmax_v1", "lmdb_version": version,
                                         "clipping": False}},
    }


class ActionQuality:
    def __init__(self, policy, *, top_k=10):
        if set(policy) != {"action", "state"} or type(top_k) is not int or top_k < 1:
            raise ValueError("QA needs independent action/state schemas and a positive top_k")
        self.policy, self.top_k = policy, top_k
        self.bounds = {}
        for kind, spec in policy.items():
            fields = spec["fields"]
            if not fields or len(set(fields)) != len(fields) or not spec["semantics"]:
                raise ValueError(f"{kind}: provide distinct fields and explicit semantics")
            occupied = set()
            for key, width in (("xyz", 3), ("quaternion", 4), ("rotation_6d", 6),
                               ("joint", None), ("unit_gripper", 1), ("encoder_gripper", 1)):
                for group in spec.get(key, ()):
                    if (not group or (width is not None and len(group) != width)
                            or len(set(group)) != len(group) or occupied.intersection(group)
                            or any(type(index) is not int or not 0 <= index < len(fields) for index in group)):
                        raise ValueError(f"{kind}: invalid {key} channel group: {group}")
                    occupied.update(group)
            if occupied != set(range(len(fields))):
                raise ValueError(f"{kind}: every channel needs an explicit semantic group")
            bounds = {fields[group[0]]: (0, 1) for group in spec.get("unit_gripper", ())}
            supplied = spec.get("bounds", {})
            required = {fields[index] for key in ("joint", "encoder_gripper")
                        for group in spec.get(key, ()) for index in group}
            if not required <= supplied.keys() or not supplied.keys() <= set(fields):
                raise ValueError(f"{kind}: explicit physical bounds required for joints and encoder grippers")
            if any(name in supplied and tuple(supplied[name]) != interval for name, interval in bounds.items()):
                raise ValueError(f"{kind}: unit gripper bounds must be [0,1]")
            bounds.update(supplied)
            for lower, upper in bounds.values():
                if not np.isfinite([lower, upper]).all() or lower >= upper:
                    raise ValueError(f"{kind}: invalid physical interval")
            self.bounds[kind] = [(fields.index(name), lower, upper) for name, (lower, upper) in bounds.items()]
            thresholds = spec.get("step_thresholds", {})
            measured = {key for key in ("xyz", "joint") if spec.get(key)}
            if spec.get("quaternion") or spec.get("rotation_6d"):
                measured.add("rotation")
            if set(thresholds) != measured:
                raise ValueError(f"{kind}: declare warn/fail thresholds for {sorted(measured)}")
            for key, (warn, fail) in thresholds.items():
                if not np.isfinite([warn, fail]).all() or not 0 < warn <= fail:
                    raise ValueError(f"{kind}: invalid {key} warn/fail thresholds")

    def inspect(self, episode):
        findings = []
        for kind, spec in self.policy.items():
            values = getattr(episode, kind)

            def add(code, level="fail", **detail):
                findings.append({"array": kind, "code": code, "level": level, **detail})

            if episode.length < 2 or values.shape != (episode.length, len(spec["fields"])):
                add("shape_mismatch", shape=list(values.shape))
                continue
            present = np.ones(episode.length, dtype=bool)
            if kind == "action" and episode.action_first_step_placeholder:
                present[0] = False
                add("action_first_step_placeholder", frames=[0])
            finite = np.isfinite(values).all(axis=1)
            if (present & ~finite).any():
                add("nonfinite", frames=np.flatnonzero(present & ~finite).tolist())
            finite &= present
            numeric = np.where(finite[:, None], values, 0).astype(np.float64, copy=False)
            dead = finite & ~np.any(numeric, axis=1)
            if dead.any():
                add("all_zero_frame", frames=np.flatnonzero(dead).tolist())
            for column, lower, upper in self.bounds[kind]:
                outside = finite & ((numeric[:, column] < lower) | (numeric[:, column] > upper))
                if outside.any():
                    add("physical_bound", field=spec["fields"][column], bounds=[lower, upper],
                        frames=np.flatnonzero(outside).tolist())
            steps = {key: [np.linalg.norm(np.diff(numeric[:, group], axis=0), axis=1)
                           for group in spec.get(key, ())] for key in ("xyz", "joint")}
            steps["rotation"] = []
            for group in spec.get("quaternion", ()):
                quat = numeric[:, group]
                norms = np.linalg.norm(quat, axis=1)
                invalid = finite & (np.abs(norms - 1) > 1e-3)
                if invalid.any():
                    add("nonunit_quaternion", columns=group, frames=np.flatnonzero(invalid).tolist())
                unit = quat / np.where(norms > 0, norms, 1)[:, None]
                dots = np.abs(np.sum(unit[:-1] * unit[1:], axis=1))
                steps["rotation"].append(np.where(invalid[:-1] | invalid[1:], 0, 2 * np.arccos(np.clip(dots, 0, 1))))
            for group in spec.get("rotation_6d", ()):
                first, second = numeric[:, group[:3]], numeric[:, group[3:]]
                first_norm = np.linalg.norm(first, axis=1, keepdims=True)
                basis_x = first / np.maximum(first_norm, 1e-12)
                orthogonal = second - np.sum(basis_x * second, axis=1, keepdims=True) * basis_x
                second_norm = np.linalg.norm(orthogonal, axis=1, keepdims=True)
                invalid = finite & ((first_norm[:, 0] < 1e-6) | (second_norm[:, 0] < 1e-6))
                if invalid.any():
                    add("degenerate_rotation_6d", columns=group, frames=np.flatnonzero(invalid).tolist())
                basis_y = orthogonal / np.maximum(second_norm, 1e-12)
                basis = np.stack((basis_x, basis_y, np.cross(basis_x, basis_y)), axis=1)
                trace = np.sum(basis[:-1] * basis[1:], axis=(1, 2))
                steps["rotation"].append(np.where(invalid[:-1] | invalid[1:], 0, np.arccos(np.clip((trace - 1) / 2, -1, 1))))
            for key, (warn, fail) in spec.get("step_thresholds", {}).items():
                for group_number, deltas in enumerate(steps[key]):
                    for level, mask in (("fail", deltas > fail), ("warn", (deltas > warn) & (deltas <= fail))):
                        mask &= finite[:-1] & finite[1:]
                        if mask.any():
                            add(f"{key}_step", level, group=group_number, maximum=float(deltas[mask].max()),
                                destination_frames=(np.flatnonzero(mask) + 1).tolist())
        return findings

    def audit(self, episodes, *, source=None, version=None, max_bad_fraction=None, minimum_clean_steps=2):
        ids = {episode.identity for episode in episodes}
        if not ids or len(ids) != len(episodes) or any(
                episode.split not in ("train", "val", "holdout", "test") for episode in episodes):
            raise ValueError("QA requires unique episode identities and explicit train/val/holdout/test splits")
        if max_bad_fraction is None and any(episode.action_first_step_placeholder for episode in episodes):
            raise ValueError("aligned first-step action placeholders require frame-skip QA")
        findings = {episode.identity: issues for episode in episodes if (issues := self.inspect(episode))}
        if max_bad_fraction is not None and (
                not source or not version or not 0 < max_bad_fraction < 1
                or type(minimum_clean_steps) is not int or minimum_clean_steps < 2):
            raise ValueError("frame-skip QA requires source/version, a fraction in (0,1) and minimum_clean_steps >= 2")
        masked, rejected_set = {}, set()
        for episode in episodes:
            masks = bad_frame_indices(findings.get(episode.identity, ()))
            if masks == {}:
                continue
            if (max_bad_fraction is not None and masks is not None
                    and usable_frame_mask(episode.length, masks, max_bad_fraction, minimum_clean_steps)):
                masked[episode.identity] = masks
            else:
                rejected_set.add(episode.identity)
        accepted = [episode for episode in episodes if episode.identity not in rejected_set]
        clean = [clean_frame_mask(episode.length, bad_frame_union(masked.get(episode.identity, {})))
                 for episode in accepted]
        channels = {}
        for kind, spec in self.policy.items():
            if not accepted:
                break
            values = np.concatenate([getattr(episode, kind)[mask] for episode, mask in zip(accepted, clean)])
            statistics = describe_channels(values)
            lower, upper = statistics["p0.1"], statistics["p99.9"]
            ranking = []
            for episode, mask in zip(accepted, clean):
                array = getattr(episode, kind)[mask]
                counts = np.count_nonzero((array < lower) | (array > upper), axis=0)
                if counts.any():
                    ranking.append({"episode_id": episode.identity, "outside_count": int(counts.sum()),
                                    "outside_fraction": float(counts.sum() / array.size),
                                    "per_channel": counts.tolist()})
            ranking.sort(key=lambda row: (-row["outside_fraction"], -row["outside_count"], row["episode_id"]))
            channels[kind] = {"fields": spec["fields"], **statistics, "tail_episodes": ranking[:self.top_k]}
        report = {"policy": self.policy, "rejected_episodes": sorted(rejected_set), "findings": findings,
                  "episode_count": len(episodes), "input_frames": sum(episode.length for episode in episodes),
                  "rejected_frames": {episode.identity: episode.length for episode in episodes
                                      if episode.identity in rejected_set},
                  "accepted_episodes": len(accepted),
                  "accepted_frames": sum(episode.length for episode in accepted), "channels": channels}
        if max_bad_fraction is not None:
            report["version"] = version
            report["bad_frames"] = {"schema": 2, "source": source, "version": version, "episodes": masked,
                                    "max_bad_fraction": max_bad_fraction, "minimum_clean_steps": minimum_clean_steps}
            report["accepted_clean_frames"] = sum(int(mask.sum()) for mask in clean)
        return report

    def fit(self, episodes, qa_report, *, version, percentile=1.0, action_trailing_skip=0):
        if percentile not in (0.5, 1.0) or action_trailing_skip not in (0, 1):
            raise ValueError("unsupported normalization percentile or action alignment")
        rejected = set(qa_report["rejected_episodes"])
        train = [episode for episode in episodes if episode.split == "train" and episode.identity not in rejected]
        if not train:
            raise ValueError("no accepted train episodes for normalization")
        manifest = qa_report.get("bad_frames")
        if manifest is not None and (manifest["version"] != version or action_trailing_skip != 0):
            raise ValueError("frame-skip fitting requires the same QA version and untrimmed time alignment")
        masked = manifest["episodes"] if manifest else {}
        masks = [clean_frame_mask(episode.length, bad_frame_union(masked.get(episode.identity, {}))) for episode in train]
        result = {"version": version, "fit_split": "train", "episode_count": len(train),
                  "frame_count": sum(int(mask.sum()) for mask in masks),
                  "rejected_episodes": sorted(rejected),
                  "excluded_non_train": {episode.identity: episode.split for episode in episodes
                                         if episode.split != "train"},
                  "percentiles": [percentile, 100 - percentile], "action_trailing_skip": action_trailing_skip}
        if manifest is not None:
            result.update(bad_frames_sha256=bad_frames_digest(manifest), fit_episode_ids=sorted(row.identity for row in train))
        for kind, spec in self.policy.items():
            selected = masks
            if kind == "action" and action_trailing_skip:
                selected = [np.r_[mask[:-action_trailing_skip], False] for mask in masks]
            values = np.concatenate([getattr(episode, kind)[mask] for episode, mask in zip(train, selected)])
            result[f"{kind}_stats"] = fit_channels(values, spec, percentile, version)
        return result
