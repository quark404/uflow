"""Evaluation artifacts go to explicit writable storage, never input buckets."""

from pathlib import Path


def writable_output_path(path):
    path = Path(path).expanduser().resolve()
    repository = Path(__file__).resolve().parent.parent
    if ((path.is_relative_to(repository) and not path.is_relative_to(repository / "evaluation/.result"))
            or str(path).startswith("/horizon-bucket/")):
        raise ValueError("evaluation outputs must use evaluation/.result or writable external storage, never bucket")
    return path


def new_output(path):
    path = writable_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("x", encoding="utf-8")
