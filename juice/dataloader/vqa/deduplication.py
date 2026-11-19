"""Read a frozen global pair exclusion index; never change input data during training."""

import json
import sqlite3
from itertools import islice
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MemberSelection:
    directory: str
    excluded: set
    shared_images: dict
    discarded_images: set

    def keep(self, index, question_index):
        return (index, question_index) not in self.excluded

    def image_key(self, index):
        return self.shared_images.get(index, f"{self.directory}::{index}")

    def image_indices(self, images, part, parts, excluded_indices=()):
        excluded = self.discarded_images | set(excluded_indices) if excluded_indices else self.discarded_images
        if not excluded:
            return range(part, images, parts)
        return islice((index for index in range(images) if index not in excluded),
                      part, None, parts)


class DedupIndex:
    def __init__(self, path):
        self.connection = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        report = json.loads(self.connection.execute("SELECT value FROM metadata WHERE key='report'").fetchone()[0])
        if (report["status"] != "complete"
                or report["identity"] != "decoded_rgb_sha256+supervision+native_question_answer"):
            self.close()
            raise ValueError("Dedup index is incomplete or has an unsupported identity")
        if "filtering" in report:
            self.close()
            raise ValueError("Use a native-pair dedup index; language filtering belongs in the reader")
        self.report = report
        self.counts = {(name, directory): (seen, images, pairs) for name, directory, seen, images, pairs
                       in self.connection.execute("SELECT * FROM members")}

    def require_members(self, members):
        selected = {(name, str(member[0])) for name, group in members.items() for member in group}
        if selected != set(self.counts):
            raise ValueError("Dedup index does not match the selected dataset directories")

    def member(self, name, directory):
        excluded = set(self.connection.execute(
            "SELECT image_index,pair_index FROM excluded WHERE dataset=? AND directory=?", (name, directory)))
        shared = dict(self.connection.execute(
            "SELECT image_index,image_hash FROM shared_images WHERE dataset=? AND directory=?", (name, directory)))
        discarded = {row[0] for row in self.connection.execute(
            "SELECT image_index FROM discarded_images WHERE dataset=? AND directory=?", (name, directory))}
        return MemberSelection(directory, excluded, shared, discarded)

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
