"""Stream original records without extracting archives or fetching missing images."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import zipfile

from juice.data.json_reader import iter_annotations


IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_MEMBER_BYTES = 128 << 20


@dataclass
class Record:
    identity: str
    images: list[bytes]
    pairs: list[tuple[str, str]]
    metadata: dict = field(default_factory=dict)


def member_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe archive member: {name}")
    return str(path)


def read_member(archive, member):
    if not member.isfile() or not 0 <= member.size <= MAX_MEMBER_BYTES:
        raise ValueError(f"invalid archive member type/size: {member.name}")
    with archive.extractfile(member) as source:
        payload = source.read(MAX_MEMBER_BYTES + 1)
    if len(payload) != member.size:
        raise ValueError(f"incomplete archive member: {member.name}")
    return payload


def tar_captions(path, *, pixelprose=False):
    current, members, seen = None, {}, set()

    def record(key, values):
        images = [value for extension, value in values.items() if extension in IMAGE_EXTENSIONS]
        if len(images) != 1 or "txt" not in values:
            raise ValueError(f"incomplete/ambiguous image-caption group: {key}")
        text = values["txt"].decode("utf-8").strip()
        metadata = json.loads(values["json"]) if "json" in values else {}
        if not isinstance(metadata, dict):
            raise ValueError(f"image metadata must be an object: {key}")
        caption = metadata.get("vlm_caption") if pixelprose else text
        return Record(key, images, [("Describe the image.", caption)],
                      {"original_caption": text, "upstream": metadata})

    with tarfile.open(path, mode="r|*") as archive:
        for member in archive:
            name = member_name(member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"links/special archive members are forbidden: {name}")
            key, separator, extension = name.rpartition(".")
            extension = extension.lower()
            if not separator or extension not in IMAGE_EXTENSIONS | {"txt", "json"}:
                raise ValueError(f"unrecognized caption member: {name}")
            if current != key:
                if current is not None:
                    yield record(current, members)
                if key in seen:
                    raise ValueError(f"noncontiguous or repeated sample key: {key}")
                seen.add(key)
                current, members = key, {}
            if extension in members:
                raise ValueError(f"duplicate modality member: {name}")
            members[extension] = read_member(archive, member)
        if current is not None:
            yield record(current, members)


def embedded_images(value):
    values = value if isinstance(value, list) else [value]
    result = []
    for image in values:
        if not isinstance(image, dict) or not isinstance(image.get("bytes"), bytes):
            raise ValueError("embedded image bytes are required; external path/URL fallback is forbidden")
        result.append(image["bytes"])
    return result


def parquet_records(path, source):
    import pyarrow.parquet as parquet

    columns = {
        "visualwebinstruct_verified": ["images", "idx", "question", "answer", "short_answer", "difficulty"],
        "docmatix_train_subset": ["images", "texts"],
        "sat_spatial_train": ["images", "question", "answers", "correct_answer", "question_type"],
        "infovqa": ["image", "questionId", "question", "answers", "image_url"],
        "dalle3": ["image", "caption", "synthetic_caption", "image_hash", "message_id", "link"],
    }[source]
    rows_seen = 0
    with parquet.ParquetFile(path) as table:
        missing = set(columns) - set(table.schema_arrow.names)
        if missing:
            raise ValueError(f"missing {source} columns: {sorted(missing)}")
        for batch in table.iter_batches(batch_size=8, columns=columns, use_threads=False):
            for row in batch.to_pylist():
                position = rows_seen
                rows_seen += 1
                image_field = "image" if source in {"infovqa", "dalle3"} else "images"
                images = embedded_images(row.pop(image_field))
                if source == "docmatix_train_subset":
                    pairs = [(text["user"], text["assistant"]) for text in row["texts"]]
                elif source == "sat_spatial_train":
                    question = row["question"]
                    options = row["answers"]
                    if options:
                        question += "\nOptions:\n" + "\n".join(str(option) for option in options)
                    pairs = [(question, row["correct_answer"])]
                elif source == "infovqa":
                    answers = row["answers"]
                    pairs = [(row["question"], answers[0] if answers else "")]
                elif source == "dalle3":
                    pairs = [("Describe the image.", row["synthetic_caption"] or row["caption"])]
                else:
                    pairs = [(row["question"], row["answer"])]
                yield Record(str(row.get("idx", row.get("questionId", position))), images, pairs, row)
        if rows_seen != table.metadata.num_rows:
            raise ValueError("parquet row count differs from footer")


def coco_captions(annotation_path, image_path):
    with zipfile.ZipFile(annotation_path) as annotations:
        with annotations.open("annotations/captions_train2014.json") as source:
            payload = json.load(source)
    captions = defaultdict(list)
    annotation_ids = defaultdict(list)
    for annotation in payload["annotations"]:
        captions[annotation["image_id"]].append(("Describe the image.", annotation["caption"]))
        annotation_ids[annotation["image_id"]].append(annotation["id"])
    with zipfile.ZipFile(image_path) as images:
        for image in payload["images"]:
            identity = image["id"]
            name = member_name("train2014/" + image["file_name"])
            info = images.getinfo(name)
            if not 0 < info.file_size <= MAX_MEMBER_BYTES:
                raise ValueError(f"invalid COCO image size: {name}")
            yield Record(str(identity), [images.read(info)], captions.pop(identity),
                         {"coco_image_id": identity, "annotation_ids": annotation_ids[identity],
                          "filename": image["file_name"]})
    if captions:
        raise ValueError("COCO captions reference images missing from the training image list")


class PartStream(io.RawIOBase):
    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    return 0
                self.current = Path(path).open("rb")
            count = self.current.readinto(buffer)
            if count:
                return count
            self.current.close()
            self.current = None

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def robopoint_records(annotation_path, parts, prefix):
    references = defaultdict(list)
    for row in iter_annotations(annotation_path):
        image = row.get("image", "")
        if image.startswith(prefix + "/"):
            references[member_name(image)].append(row)
    if not references:
        raise ValueError(f"no selected RoboPoint annotations: {prefix}")
    with PartStream(parts) as raw, io.BufferedReader(raw) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                name = member_name(member.name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"unsafe RoboPoint archive entry: {name}")
                rows = references.pop(name, None)
                if rows is None:
                    continue
                pairs = []
                for row in rows:
                    turns = row["conversations"]
                    if len(turns) % 2:
                        raise ValueError(f"unpaired RoboPoint conversation: {row['id']}")
                    for position in range(0, len(turns), 2):
                        question, answer = turns[position:position + 2]
                        if question["from"] != "human" or answer["from"] != "gpt":
                            raise ValueError(f"invalid RoboPoint conversation roles: {row['id']}")
                        pairs.append((question["value"].replace("<image>", "").strip(), answer["value"]))
                yield Record(name, [read_member(archive, member)], pairs,
                             {"subset": prefix, "annotation_ids": [row["id"] for row in rows]})
    if references:
        raise ValueError(f"RoboPoint media missing {len(references)} annotated images")


def records(job, paths):
    reader = job["reader"]
    if reader in {"tar_caption", "pixelprose"}:
        yield from tar_captions(paths[0], pixelprose=reader == "pixelprose")
    elif reader == "parquet":
        yield from parquet_records(paths[0], job["raw_source"])
    elif reader == "coco":
        yield from coco_captions(paths[0], paths[1])
    elif reader == "robopoint":
        yield from robopoint_records(paths[0], paths[1:], job["subset"])
    else:
        raise ValueError(f"unknown source reader: {reader}")
