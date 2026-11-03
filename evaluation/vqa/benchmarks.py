"""Benchmark inventory pinned to the requested JUICE evaluation document."""

REFERENCE_COMMIT = "7e5da82244b7420169ebd97fb869e3ce32b8bd0b"
REFERENCE_DOCUMENT = f"https://github.com/Ced3-han/JUICE-Code/blob/{REFERENCE_COMMIT}/docs/EVAL_VQA.md"


def _entry(name, split, metric, source_dir, patterns, total, shards, image_dir=None):
    return {"name": name, "split": split, "metric": metric, "source_dir": source_dir,
            "patterns": patterns, "total": total, "kept": sum(shards), "shards": shards, "image_dir": image_dir}


BENCHMARKS = {
    "vqav2_n1000": _entry("VQAv2 n1000", "val2014 fixed n1000", "vqa_soft_accuracy", "vqav2",
                         ["v2_OpenEnded_mscoco_val2014_questions.json", "v2_mscoco_val2014_annotations.json"],
                         1000, [1000], "coco/val2014"),
    "okvqa": _entry("OK-VQA", "val2014", "vqa_soft_accuracy", "OK-VQA/data",
                   ["val2014-*.parquet"], 5046, [1257] * 4, "coco/val2014"),
    "vizwiz": _entry("VizWiz", "val", "vqa_soft_accuracy", "VizWiz-VQA/data",
                    ["val-*.parquet"], 4319, [1068] * 4),
    "pope": _entry("POPE", "COCO random/popular/adversarial", "accuracy", "POPE/output/coco",
                  [f"coco_pope_{split}.json" for split in ("random", "popular", "adversarial")],
                  9000, [2250] * 4, "coco/val2014"),
    "mme": _entry("MME", "test", "mme_perception_cognition", "MME/data",
                 ["test-*.parquet"], 2374, [594, 594, 593, 593]),
    "gqa": _entry("GQA", "testdev-balanced", "accuracy", "GQA",
                 ["testdev_balanced_instructions/*.parquet", "testdev_balanced_images/*.parquet"],
                 12578, [3145, 3145, 3144, 3144]),
    "mmbench": _entry("MMBench", "dev English", "letter_accuracy", "MMBench/en",
                     ["dev-*.parquet"], 4329, [960, 959, 959, 959]),
    "ai2d": _entry("AI2D", "test", "letter_accuracy", "ai2d/data",
                  ["test-*.parquet"], 3088, [771] * 4),
    "mmmu": _entry("MMMU", "validation, 30 subjects", "letter_accuracy", "MMMU",
                  ["*/validation-*.parquet"], 900, [156, 156, 155, 155]),
    "scienceqa_img": _entry("ScienceQA-IMG", "test, image questions", "letter_accuracy", "ScienceQA/ScienceQA-IMG",
                           ["test-*.parquet"], 2017, [429, 429, 428, 428]),
    "realworldqa": _entry("RealWorldQA", "test, multiple choice", "letter_accuracy", "RealWorldQA/data",
                         ["test-*.parquet"], 765, [107, 107, 107, 106]),
    "vqav2_testdev": _entry("VQAv2 test-dev", "test-dev2015", "submission_only", "vqav2",
                          ["v2_OpenEnded_mscoco_test-dev2015_questions.json"],
                          107394, [26849, 26849, 26848, 26848], "coco/test2015"),
}


def select_benchmarks(value):
    names = [name for name in BENCHMARKS if name != "vqav2_testdev"] if value == "all" else value.split(",")
    if not names or len(set(names)) != len(names) or set(names) - BENCHMARKS.keys():
        raise ValueError("select the reference benchmark names or all; training dataset names are not benchmarks")
    return names
