"""What’sUp six-way set inventory and per-image spatial-choice accuracy."""

import re

from evaluation.vqa.core.base import StratifiedBenchmark
from evaluation.vqa.core.registry import register_benchmark

SPLITS = {"Controlled_Images_A": 412, "Controlled_Images_B": 408, "COCO_QA_one_obj": 2247,
          "COCO_QA_two_obj": 440, "VG_QA_one_obj": 1160, "VG_QA_two_obj": 291}


@register_benchmark("whatsup")
class WhatsUpBenchmark(StratifiedBenchmark):
    order = 13
    definition = {"name": "What'sUp", "split": "all 6 native groups", "metric": "caption_choice_accuracy",
                  "total": 4958, "kept": 4958, "shards": list(SPLITS.values())}
    scorer_version = "whatsup_number_or_caption_v1"
    prompt_version = "whatsup_option_number_v1"

    def format_prompt(self, sample, *, append_short_answer=False):
        prompt = sample["question"].removesuffix("\nAnswer with the correct option text.")
        return f"{prompt}\nAnswer with the option number."

    def breakdowns(self, item):
        combined = {"Controlled": "controlled_ab", "COCO": "coco", "VG": "vg"}[item["category"].split("_")[0]]
        return {**super().breakdowns(item), "per_group": (combined,), "per_relation": (item["relation"],)}

    def score_prediction(self, prediction, item, data):
        number = re.fullmatch(r"\s*(?:\(([1-9])\)|([1-9]))[.!]?\s*", prediction)
        if number is not None:
            choice = int(number[1] or number[2])
            if 1 <= choice <= len(item["options"]):
                return float(choice == item["answer_number"]), "ok"
        normalized = " ".join(prediction.casefold().split()).rstrip(".")
        for index, option in enumerate(item["options"], 1):
            if normalized == " ".join(option.casefold().split()).rstrip("."):
                return float(index == item["answer_number"]), "fallback"
        return 0., "unparsed"
