"""Summarize adjust_bottle right-arm traces from a denoising-step comparison."""

import argparse
import json
from pathlib import Path

import numpy as np


def describe(values):
    if not values:
        return None
    return {
        "count": len(values),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def rotation_change(first, second):
    quaternions = []
    for vector in (first, second):
        angle = np.linalg.norm(vector)
        quaternions.append(np.concatenate(([np.cos(angle / 2)], vector * 0.5 * np.sinc(angle / (2 * np.pi)))))
    dot = np.clip(abs(np.dot(*quaternions)), 0, 1)
    return float(2 * np.arccos(dot))


def summarize(root, steps):
    run = root / f"steps_{steps}"
    status_path = run / "status.json"
    result = {"denoise_steps": steps, "status": "not_started"}
    if not status_path.exists():
        return result
    status = json.loads(status_path.read_text())
    result["status"] = status["status"]
    if status["status"] != "complete":
        result["error"] = status.get("error")
        return result
    job = run / "demo_clean/adjust_bottle"
    rows = [json.loads(line) for line in (job / "actions.jsonl").read_text().splitlines() if line.strip()]
    summary = json.loads((job / "summary.json").read_text())
    episode = json.loads((job / "episodes.jsonl").read_text().splitlines()[0])
    groups = {name: {"position_cm": [], "rotation_rad": []} for name in ("within", "boundary")}
    for previous, current in zip(rows, rows[1:]):
        label = "boundary" if current["new_chunk"] else "within"
        old = np.asarray(previous["predicted_eef7"])[7:14]
        new = np.asarray(current["predicted_eef7"])[7:14]
        groups[label]["position_cm"].append(float(np.linalg.norm(new[:3] - old[:3]) * 100))
        groups[label]["rotation_rad"].append(rotation_change(old[3:6], new[3:6]))
    result.update(
        success=episode["success"],
        environment_steps=episode["steps"],
        trace_rows=len(rows),
        elapsed_seconds=summary["elapsed_seconds"],
        right_arm_prediction_changes={name: {metric: describe(values) for metric, values in metrics.items()}
                                      for name, metrics in groups.items()},
        action_trace=str(job / "actions.jsonl"),
        video=str(run / "right_arm_episode.mp4"),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("steps", type=int, nargs="+")
    args = parser.parse_args()
    result = {
        "interpretation": "One closed-loop episode per setting; trajectories may diverge, not a success rate.",
        "runs": [summarize(args.root, step) for step in args.steps],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
