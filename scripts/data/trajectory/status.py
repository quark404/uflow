"""Report per-source full catalog readiness without loading actions or images."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path

from juice.dataloader.trajectory.catalog import connect_readonly, writable_output
from juice.dataloader.trajectory.collection import collection_sources, write_report


def collection_status(config_path, selected_sources=None):
    _, sources, inventory_hash = collection_sources(config_path, selected_sources)
    results = {}
    for source in sources:
        result = {"family": source["options"]["family"], "catalog_state": "missing",
                  "catalog": source["catalog"], "normalization": source["normalization"],
                  "splits": {split: {"full_index_ready": False} for split in source["splits"]}}
        if Path(source["catalog"]).is_file():
            try:
                with closing(connect_readonly(source["catalog"])) as connection:
                    row = connection.execute("SELECT value FROM metadata WHERE key='report'").fetchone()
                    if row is None:
                        raise ValueError("published catalog has no completion report")
                    report = json.loads(row[0])
                    state = "ready" if report["status"] == "complete" and not report["pack_failures"] else "failed"
                    if (report.get("source") != source["name"]
                            or report.get("primary_camera") != source["primary_camera"]):
                        state = "stale"
                    result.update(catalog_state=state, checked_at=report["checked_at"],
                                  pack_failures=report["pack_failures"], episode_issues=report["episode_issues"],
                                  duplicate_uuid_rows_excluded=report["duplicate_uuid_rows_excluded"],
                                  pack_failure_examples=[dict(row) for row in connection.execute(
                                      "SELECT path,error FROM packs WHERE status='failed' ORDER BY path LIMIT 20")])
                    result["splits"] = {
                        split: {**report["splits"][split],
                                "full_index_ready": state == "ready" and report["splits"][split]["eligible_episodes"] > 0}
                        for split in source["splits"]
                    }
            except Exception as error:
                result.update(catalog_state="unreadable", error=str(error))
                result["splits"] = {split: {"full_index_ready": False} for split in source["splits"]}
        results[source["name"]] = result
    return {"checked_at": datetime.now().astimezone().isoformat(), "inventory_sha256": inventory_hash,
            "config": str(Path(config_path).resolve()), "source_count": len(results),
            "catalog_states": dict(Counter(result["catalog_state"] for result in results.values())),
            "all_train_indexes_ready": all(result["splits"].get("train", {}).get("full_index_ready", False)
                                            for result in results.values()),
            "scope": "published_catalog_metadata_only_not_full_media_or_training_validation",
            "counting": "per_source_before_cross_source_alias_dedup_do_not_sum",
            "source_packs_rechecked": False, "task_windows_generated": False, "model_training_run": False,
            "sources": results}


def markdown_status(report):
    lines = ["# HWM 各来源 full 索引状态", "", f"快照时间：{report['checked_at']}。重新运行 status 命令可更新。", "",
             "full = 保留来源过滤规则、划分隔离和去重后，选择该 split 的全部合格轨迹，不设置 episode 上限。",
             "这是目录就绪检查，不是全图片/动作验证，也不是异构动作联合训练就绪检查。",
             "各来源计数尚未做跨来源别名去重，不可直接相加；未发布目录的数量记为 —，不是零。", "",
             "| 来源 | 家族 | 目录状态 | train轨迹 | train时间步 | val轨迹 | test轨迹 | train全量索引可加载 |",
             "|---|---|---|---:|---:|---:|---:|---|"]
    for name, source in report["sources"].items():
        splits = source["splits"]
        train = splits.get("train", {})
        lines.append(f"| {name} | {source['family']} | {source['catalog_state']} | "
                     f"{train.get('eligible_episodes', '—')} | {train.get('timesteps', '—')} | "
                     f"{splits.get('val', {}).get('eligible_episodes', '—')} | "
                     f"{splits.get('test', {}).get('eligible_episodes', '—')} | "
                     f"{'是' if train.get('full_index_ready') else '否'} |")
    lines.extend(["", "归一化仍以来源配置为准；deferred 不允许直接进入训练。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/trajectory/sources/hwm.yaml")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--output", default="outputs/data-check/hwm-full/status.json")
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    report = collection_status(args.config, args.sources)
    write_report(args.output, report)
    writable_output(Path(args.output).with_suffix(".md")).write_text(markdown_status(report))
    print(json.dumps({key: value for key, value in report.items() if key != "sources"}, ensure_ascii=False), flush=True)
    print(f"Report: {args.output}", flush=True)
    if args.require_ready and not report["all_train_indexes_ready"]:
        raise SystemExit("Some full train indexes are unavailable; see the per-source report.")


if __name__ == "__main__":
    main()
