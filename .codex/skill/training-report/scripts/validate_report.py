"""Check report evidence hashes, relative links and cluster-only artifact scope."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import argparse

from PIL import Image


def validate(directory):
    report = (directory / "REPORT.md").read_text()
    evidence = json.loads((directory / "evidence-index.json").read_text())
    statistics = json.loads((directory / "report-statistics.json").read_text())
    if evidence.get("run_scope") != "cluster_only" or statistics.get("run_scope") != "cluster_only":
        raise ValueError("Cluster-only artifact scope is required")
    for source in evidence["sources"]:
        path = Path(source["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Evidence changed: {source['id']}")
        if "local_5090" in str(path):
            raise ValueError("Other-run evidence is outside this report's scope")
    links = re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', report)
    for target in links:
        if target.startswith(("http:", "https:")) or not (directory / target).resolve().is_file():
            raise ValueError(f"Invalid local report link: {target}")
    if "local4_full_" in report or "loss-comparison.png" in report or report.count("```") % 2:
        raise ValueError("Report contains obsolete mixed-run content or unbalanced code fences")
    with Image.open(directory / "cluster-loss.png") as image:
        image.verify()
    result = {"status": "PASS", "run_scope": "cluster_only",
              "checked_at": datetime.now(timezone.utc).isoformat(), "hashed_evidence_files": len(evidence["sources"]),
              "relative_links_checked": len(links),
              "report_sha256": hashlib.sha256((directory / "REPORT.md").read_bytes()).hexdigest(),
              "limits": "Artifact-integrity checks only; no new model evaluation or checkpoint readback."}
    (directory / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.directory.resolve()), indent=2))


if __name__ == "__main__":
    main()
