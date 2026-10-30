"""Optional JFS reports for read-only data checks; stdout is the default."""

import argparse
import json
from pathlib import Path


def report_path(value):
    path = Path(value).expanduser().resolve()
    if not path.is_relative_to("/jfs-public"):
        raise argparse.ArgumentTypeError("reports must be written under /jfs-public, not home or the source bucket")
    return path


def write_report(report, path=None):
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if path is not None:
        path = report_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)
