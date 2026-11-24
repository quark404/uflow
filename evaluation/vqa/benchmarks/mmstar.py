"""MMStar native option-letter accuracy and original capability labels."""

import re

from evaluation.vqa.core.base import StratifiedBenchmark
from evaluation.vqa.core.registry import register_benchmark

CATEGORIES = dict.fromkeys(("coarse perception", "fine-grained perception", "instance reasoning",
                            "logical reasoning", "science & technology", "math"), 250)


@register_benchmark("mmstar")
class MMStarBenchmark(StratifiedBenchmark):
    order = 14
    definition = {"name": "MMStar", "split": "val", "metric": "strict_option_accuracy",
                  "total": 1500, "kept": 1500, "shards": [1500]}
    scorer_version = "mmstar_strict_option_letter_v1"
    prompt_version = "mmstar_option_letter_v1"

    def format_prompt(self, sample, *, append_short_answer=False):
        question = sample["question"]
        return question if question.startswith("Hint:") else f"{question}\nAnswer with the option letter."

    def breakdowns(self, item):
        return {**super().breakdowns(item), "per_l2_category": (item["l2_category"],)}

    def score_prediction(self, prediction, item, data):
        letter = re.fullmatch(r"\s*(?:answer\s*:\s*|(?:the )?answer is\s+)?(?:\(([A-D])\)|([A-D]))[.!]?\s*",
                              prediction, re.IGNORECASE)
        if letter is None:
            return 0., "unparsed"
        choice = (letter[1] or letter[2]).upper()
        if choice not in item["option_letters"]:
            return 0., "unparsed"
        return float(choice == item["answer_letter"]), "ok"
