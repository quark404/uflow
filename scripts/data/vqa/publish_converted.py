"""Publish each fully converted dataset, retaining JFS and using the existing safe copier."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import time

import yaml

from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source
from juice.dataloader.vqa.datasets import get_source
from scripts.data.vqa import transfer
from scripts.data.vqa.pretrain.download import write_json


def publish_dataset(name, definition, source_root, bucket_root, bandwidth_kib, *, split="train"):
    source_root = transfer.within(source_root, transfer.SOURCE_ROOT, exists=True)
    bucket_root = transfer.within(
        bucket_root, transfer.BUCKET_ROOT / "uflow-data" / "images_01", exists=False)
    source = get_source(definition["source"]).reader_spec({
        "root": str(source_root / name), "split": split,
        "usage": {"train": "train", "validation": "evaluation_only"}[split]})
    target = dict(source, root=str(bucket_root / name))
    directory, marker = checked_source(source, training=split == "train")
    job = {"family": "uflow-data", "name": name, "source_spec": source, "target_spec": target,
           "images": marker["images"], "pairs": marker["questions"],
           "marker_sha256": transfer.digest(directory / "COMPLETED.json")}
    result = transfer.copy_one(job, bandwidth_kib)
    receipt = {"status": "complete", "source_preserved": True, **result}
    transfer.create_json(source_root / name / "publication.json", receipt)
    print(json.dumps({"event": "lmdb_published", "dataset": name, "root": target["root"],
                      "images": marker["images"], "pairs": marker["questions"]}), flush=True)
    return receipt


def publish_ready(config, evidence, *, wait_for_conversion=False, workers=2, bandwidth_kib=65536):
    evidence = transfer.within(evidence, transfer.SOURCE_ROOT, exists=False)
    evidence.mkdir(parents=True, exist_ok=False)
    pending, active, completed = set(config["datasets"]), {}, {}
    source_root = Path(config["output_root"])
    started = time.monotonic()

    def progress():
        write_json(evidence / "status.json", {
            "pending_conversion": sorted(pending), "publishing": sorted(active.values()),
            "completed": completed, "seconds": time.monotonic() - started})

    with ThreadPoolExecutor(max_workers=workers) as executor:
        while pending or active:
            for name in sorted(pending):
                receipt_path = source_root / name / "publication.json"
                if receipt_path.exists():
                    result = json.loads(receipt_path.read_text())
                    spec = get_source(config["datasets"][name]["source"]).reader_spec({
                        "root": str(source_root / name), "split": config["datasets"][name].get("split", "train"),
                        "usage": "evaluation_only" if config["datasets"][name].get("split") == "validation" else "train"})
                    target = dict(spec, root=str(Path(config["bucket_root"]) / name))
                    if result["status"] != "complete" or result["source_spec"] != spec or result["target_spec"] != target:
                        raise RuntimeError(f"{name}: publication receipt does not match the requested source/destination")
                    for published_spec in (spec, target):
                        directory, _ = checked_source(published_spec, training=spec["split"] == "train")
                        if transfer.digest(directory / "COMPLETED.json") != result["marker_sha256"]:
                            raise RuntimeError(f"{name}: publication completion identity changed")
                    completed[name] = {"images": result["images"], "pairs": result["pairs"]}
                    pending.remove(name)
                    continue
                status_path = source_root / name / "conversion_status.json"
                if not status_path.exists():
                    continue
                status = json.loads(status_path.read_text())
                if status["state"] == "failed":
                    raise RuntimeError(f"{name}: upstream conversion failed: {status['error']}")
                if status["state"] != "complete" or len(active) == workers:
                    continue
                future = executor.submit(publish_dataset, name, config["datasets"][name],
                                         source_root, config["bucket_root"], bandwidth_kib,
                                         split=config["datasets"][name].get("split", "train"))
                active[future] = name
                pending.remove(name)
            progress()
            if active:
                done, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
                for future in done:
                    name = active.pop(future)
                    result = future.result()
                    completed[name] = {"images": result["images"], "pairs": result["pairs"]}
            elif pending:
                if not wait_for_conversion:
                    raise RuntimeError(f"Full conversions are not ready: {sorted(pending)}")
                time.sleep(30)
    progress()
    transfer.create_json(evidence / "COMPLETED.json", {"status": "complete", "datasets": completed})
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/vqa/conversion.yaml")
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--bandwidth-kib", type=int, default=65536)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or args.bandwidth_kib <= 0:
        parser.error("use 1–4 publishers and a positive per-publisher bandwidth")
    config = yaml.safe_load(Path(args.config).read_text())
    if args.datasets:
        config["datasets"] = {name: config["datasets"][name] for name in args.datasets}
    publish_ready(config, args.evidence,
                  wait_for_conversion=args.wait, workers=args.workers, bandwidth_kib=args.bandwidth_kib)


if __name__ == "__main__":
    main()
