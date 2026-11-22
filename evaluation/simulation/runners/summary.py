"""Summarize completed episodes without extrapolating incomplete campaigns."""


def _counts(rows):
    total = len(rows)
    completed = sum(row["status"] in ("success", "policy_fail") for row in rows)
    success = sum(row["status"] == "success" for row in rows)
    return {
        "success": success,
        "completed": completed,
        "total": total,
        "env_error": sum(row["status"] == "env_error" for row in rows),
        "execution_error": sum(row["status"] == "execution_error" for row in rows),
        "success_over_completed": success / completed if completed else None,
        "completed_over_total": completed / total if total else None,
        "status": "complete" if total and completed == total else "incomplete",
    }


def summarize(rows, manifest=None):
    groups = {}
    for row in rows:
        key = f"{row['mode']}/{row['task']}"
        groups.setdefault(key, []).append(row)
    counts = _counts(rows)
    identities = lambda items: {(row["mode"], row["task"], row["seed"]) for row in items}
    complete_standard = (manifest is not None and manifest.get("standard_protocol")
                         and counts["total"] == counts["completed"] == 10000
                         and identities(rows) == identities(manifest["episodes"]))
    return {**counts, "official_success_rate": (
        counts["success"] / 10000 if complete_standard else None
    ), "groups": {key: _counts(group) for key, group in groups.items()}}
