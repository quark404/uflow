"""Interface shared by independently registered prepared-probe benchmarks."""

from abc import ABC, abstractmethod
from collections import defaultdict
import json
from pathlib import Path


class BaseBenchmark(ABC):
    definition = None
    order = 0
    requires_annotations = False
    scorer_version = "reference_v1"
    native_probe = False
    visual_protocol = "single_image"
    prompt_version = "frozen_probe_v1"

    def load_probes(self, probe_root, image_root):
        """Read published probes; image_file remains relative to image_root."""
        return self.load_probe_directory(Path(probe_root) / self.key)

    def load_probe_directory(self, directory):
        return [item for path in self.probe_files(directory)
                for item in json.loads(path.read_text())['items']]

    def probe_files(self, directory):
        return sorted(Path(directory).glob('probe_shard*.json'),
                      key=lambda path: int(path.stem.removeprefix('probe_shard')))

    def format_prompt(self, sample, *, append_short_answer=False):
        # Published probes already contain the reference protocol's final prompt.
        return sample['question']

    @abstractmethod
    def compute_metrics(self, predictions, references):
        """Score predictions against prepared items and/or annotations."""

    def format_metrics(self, metrics):
        return f"| {self.definition['name']} | {metrics['accuracy']:.4f} |"

    def summary_value(self, metrics):
        return metrics["accuracy"]


class ShortAnswerBenchmark(BaseBenchmark):
    requires_annotations = True

    def compute_metrics(self, predictions, references):
        from evaluation.vqa.core.metrics import vqa_accuracy
        return vqa_accuracy(predictions, references['annotations'])


class MultipleChoiceBenchmark(BaseBenchmark):
    def compute_metrics(self, predictions, references):
        from evaluation.vqa.core.metrics import mcq_accuracy
        return mcq_accuracy(predictions, references['items'])


class StratifiedBenchmark(BaseBenchmark):
    """New native probes share the same per-item scorer for counts and paired analysis."""

    native_probe = True

    @abstractmethod
    def score_prediction(self, prediction, item, data):
        """Return a score in [0, 1] and parse status."""

    def breakdowns(self, item):
        return {"per_category": (item["category"],)}

    def is_binary(self, item):
        return True

    def compute_metrics(self, predictions, references):
        from evaluation.vqa.core.metrics import question_records

        items = {item["question_id"]: item for item in references["items"]}
        scores = [record for record in question_records(self, references, predictions)
                  if record["parse_status"] != "filtered"]
        groups = defaultdict(lambda: defaultdict(list))
        for record in scores:
            for field, labels in self.breakdowns(items[record["question_id"]]).items():
                for label in labels:
                    groups[field][label].append(record["score"])
        return {"n": len(scores), "accuracy": sum(record["score"] for record in scores) / len(scores),
                **{field: {label: {"n": len(values), "accuracy": sum(values) / len(values)}
                           for label, values in sorted(labels.items())} for field, labels in groups.items()}}
