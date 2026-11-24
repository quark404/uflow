"""RoboSpatial-Home binary judgments and normalized point-in-mask scoring."""

import ast
from pathlib import Path
import re

from PIL import Image

from evaluation.vqa.core.base import StratifiedBenchmark
from evaluation.vqa.core.registry import register_benchmark

CATEGORIES = {"compatibility": 105, "configuration": 123, "context": 122}
NATIVE_COORDINATE_INSTRUCTION = (
    " Your answer should be formatted as a list of tuples, i.e. [(x1, y1), ...], where each tuple contains the "
    "x and y coordinates of a point satisfying the conditions above. The coordinates should be between 0 and 1, "
    "indicating the normalized pixel locations of the points."
)


@register_benchmark("robospatial_home")
class RoboSpatialHomeBenchmark(StratifiedBenchmark):
    order = 12
    definition = {"name": "RoboSpatial-Home", "split": "all 3 native categories",
                  "metric": "yes_no_and_mask_accuracy", "total": 350, "kept": 350,
                  "shards": list(CATEGORIES.values())}
    scorer_version = "robospatial_home_mask_hit_fraction_v1"
    visual_protocol = "single_image_context_full_frame_v1"
    prompt_version = "robospatial_home_compact_coordinate_format_v1"

    def format_prompt(self, sample, *, append_short_answer=False):
        question = sample["question"]
        if sample["category"] == "context" and question.endswith(NATIVE_COORDINATE_INSTRUCTION):
            task = question.removesuffix(NATIVE_COORDINATE_INSTRUCTION)
            return f"{task} Return [(x1, y1), ...] with x and y normalized to [0, 1]."
        return question

    def is_binary(self, item):
        return item["category"] != "context"

    def score_prediction(self, prediction, item, data):
        if self.is_binary(item):
            token = re.fullmatch(r"\s*(yes|no)[.!]?\s*", prediction, re.IGNORECASE)
            if token is None:
                return 0., "unparsed"
            return float(token[1].casefold() == item["answer"].casefold()), "ok"
        try:
            points = ast.literal_eval(prediction.strip())
        except (ValueError, SyntaxError):
            return 0., "unparsed"
        if (not isinstance(points, list) or not points
                or any(not isinstance(point, (tuple, list)) or len(point) != 2
                       or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in point)
                       for point in points)):
            return 0., "unparsed"
        with Image.open(Path(data["image_root"]) / item["mask_file"]) as source, source.convert("L") as mask:
            hits = sum(mask.getpixel((min(int(x * mask.width), mask.width - 1),
                                      min(int(y * mask.height), mask.height - 1))) > 0 for x, y in points)
        return hits / len(points), "ok"
