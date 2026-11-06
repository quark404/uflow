"""Summarize local timed training without claiming held-out performance."""

import argparse
import json
import math
from pathlib import Path

import torch

from analyze_loss import metric_comparison, read_json, read_records


def assess(run_dir):
    config = read_json(run_dir / "config.json", {})
    records = read_records(run_dir / "log.jsonl")
    result = read_json(run_dir / "result.json", {})
    process = read_json(run_dir / "process_exit.json", {})
    invalid = [{"step": record.get("step"), "metric": key} for record in records
               for key, value in record.items() if isinstance(value, (int, float)) and not math.isfinite(value)]
    after_warmup = [record for record in records if record["step"] > config.get("warmup_steps", 100)]
    early, late = (after_warmup[:100], after_warmup[-100:]) if len(after_warmup) >= 200 else ([], [])
    if process.get("exit_code", 0) != 0:
        status = "failed"
    elif invalid:
        status = "nonfinite_metrics"
    elif (process.get("exit_code") == 0 and result.get("reason") == "time_budget"
          and config.get("max_runtime_seconds") == 86400):
        status = "completed_time_budget"
    elif process or result:
        status = "incomplete"
    else:
        status = "running_or_not_started"
    checkpoint_readback = None
    if result and process.get("exit_code") == 0:
        checkpoint = run_dir / "checkpoints" / f"checkpoint_{result['step']:06d}.pt"
        try:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            checkpoint_readback = (payload.get("step") == result["step"]
                and all(bool(payload.get(key)) for key in ("model", "ema", "ema_fast", "optimizer"))
                and all(torch.isfinite(tensor).all().item() for tensor in payload["model"].values()))
        except Exception as error:
            checkpoint_readback = False
            result = result | {"checkpoint_error": str(error)}
        if not checkpoint_readback:
            status = "checkpoint_readback_failed"
    return {"status": status, "result": result, "process": process,
            "last_step": records[-1]["step"] if records else 0, "logged_steps": len(records),
            "samples_seen": records[-1].get("samples_seen", 0) if records else 0,
            "checkpoint_readback": checkpoint_readback, "nonfinite_metrics": invalid,
            "scope": "Training-loss trend only; no held-out evaluation or convergence claim.",
            "comparison": "First versus last 100 non-overlapping logged observations after warmup, not 100 optimizer steps.",
            "loss_comparisons": {metric: metric_comparison(early, late, metric)
                                 for metric in ("loss", "loss_vqa", "loss_trajectory")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if any(run_dir.is_relative_to(root) for root in ("/horizon-bucket", "/jfs-public")):
        parser.error("Reports must stay on local disk")
    report = assess(run_dir)
    (run_dir / "assessment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "last_step", "checkpoint_readback")}))


if __name__ == "__main__":
    main()
