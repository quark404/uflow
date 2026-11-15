"""Source formats normalize to an image path and a caption, never copied files."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from juice.dataloader.vqa.adapters.allava import allava_caption
from juice.dataloader.vqa.adapters.image_caption import image_caption
from juice.dataloader.common.json_reader import iter_annotations


@dataclass(frozen=True)
class DatasetAdapter:
    iter_rows: Callable[[Path], Iterable[dict]]
    normalize: Callable[[dict], tuple[str, str] | None]


ADAPTERS = {
    "allava_caption": DatasetAdapter(iter_annotations, allava_caption),
    "image_caption": DatasetAdapter(iter_annotations, image_caption),
}
