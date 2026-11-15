"""Dataset identity and raw-row schema, independent of storage and sampling."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class VQASource:
    name: str
    source: str
    kinds: tuple[str, ...] = ("vqa",)
    format: str = "grouped_image_vqa_v2"
    adapter: str | None = None
    label: str = ""
    raw_sources: tuple[str, ...] = ()
    raw_reader: str | None = None
    columns: tuple[str, ...] = ()
    normalize_row: Callable | None = None

    def reader_spec(self, overrides):
        adapter = overrides.get("adapter", self.adapter or f"lmdb_{self.kinds[0]}")
        allowed = {f"lmdb_{kind}" for kind in self.kinds}
        if self.adapter is not None:
            allowed.add(self.adapter)
        if adapter not in allowed:
            raise ValueError(f"{self.name}: reader supervision is not supported by this dataset")
        defaults = {"adapter": adapter}
        if adapter.startswith("lmdb_"):
            defaults.update(source=self.source, format=self.format)
        result = {**defaults, **overrides}
        if result.get("source", self.source) != self.source:
            raise ValueError(f"{self.name}: reader source belongs to another dataset")
        return result
