"""Convert RoboTwin campaign summary JSON to a concise Markdown report."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def rate(value):
    return "未完成" if value is None else f"{value:.2%}"


def render_report(report):
    if "official_success_rate" in report:
        official = (rate(report["official_success_rate"]) if report["status"] == "complete"
                    and report["official_success_rate"] is not None
                    else "非标准协议" if report["status"] == "complete" else "未完成")
        lines = ["# RoboTwin 评测结果", "",
                 f"成功 / 已完成：{report['success']} / {report['completed']} "
                 f"（{rate(report['success_over_completed'])}）",
                 f"已完成 / 总数：{report['completed']} / {report['total']} "
                 f"（{rate(report['completed_over_total'])}）",
                 f"正式成功率：{official}",
                 f"env_error：{report['env_error']}；execution_error：{report['execution_error']}",
                 "", "| 场景 | 任务 | 成功 / 已完成 | 已完成 / 总数 |",
                 "|---|---|---:|---:|"]
        for key, group in sorted(report["groups"].items()):
            mode, task = key.split("/", 1)
            lines.append(f"| {mode} | {task} | {group['success']} / {group['completed']} | "
                         f"{group['completed']} / {group['total']} |")
        return "\n".join(lines) + "\n"
    groups = report["groups"] if "groups" in report else report["tasks"]
    overall_rate = report["success_rate"] if "success_rate" in report else report["overall_success_rate"]
    tasks = defaultdict(list)
    lines = [
        "# RoboTwin 评测结果",
        "",
        f"整体成功率：{rate(overall_rate)}",
        f"成功 / 已完成 / 计划：{report['successes']} / {report['completed']} / {report['planned']}",
        "",
        "成功率仅在对应的计划回合全部完成时展示；执行错误不计为任务失败。",
        "",
        "## 各任务",
        "",
        "| 任务 | 成功 / 已完成 / 计划 | 成功率 |",
        "|---|---:|---:|",
    ]
    for key, group in groups.items():
        mode, task = key.split("/", 1)
        tasks[task].append((mode, group))
    for task, rows in sorted(tasks.items()):
        successes = sum(row["successes"] for _, row in rows)
        completed = sum(row["completed"] for _, row in rows)
        planned = sum(row["target"] if "target" in row else row["planned"] for _, row in rows)
        success_rate = successes / planned if planned and all(row["success_rate"] is not None for _, row in rows) else None
        lines.append(f"| {task} | {successes} / {completed} / {planned} | {rate(success_rate)} |")
    lines.extend(["", "## 各场景", "", "| 场景 | 任务 | 成功 / 已完成 / 计划 | 成功率 |",
                  "|---|---|---:|---:|"])
    for task, rows in sorted(tasks.items()):
        for mode, row in sorted(rows):
            planned = row["target"] if "target" in row else row["planned"]
            lines.append(f"| {mode} | {task} | {row['successes']} / {row['completed']} / {planned} | "
                         f"{rate(row['success_rate'])} |")
    if report.get("protocol_note"):
        lines.extend(["", report["protocol_note"]])
    return "\n".join(lines) + "\n"


def write_report(summary, output, *, overwrite=False):
    summary, output = Path(summary), Path(output)
    text = render_report(json.loads(summary.read_text()))
    if not overwrite and output.exists():
        raise FileExistsError(f"report already exists: {output}")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as temporary:
        temporary.write(text)
    Path(temporary.name).replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    write_report(args.summary, args.output or args.summary.with_suffix(".md"))


if __name__ == "__main__":
    main()
