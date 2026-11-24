"""Interface shared by independently registered prepared-probe benchmarks."""

from abc import ABC, abstractmethod
import json
from pathlib import Path


class BaseBenchmark(ABC):
    definition = None
    order = 0
    requires_annotations = False
    scorer_version = "reference_v1"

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
