"""MME prepared-probe benchmark."""

from evaluation.vqa.core.base import BaseBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('mme')
class MmeBenchmark(BaseBenchmark):
    requires_annotations = True
    order = 4
    definition = {'name': 'MME',
     'split': 'test',
     'metric': 'mme_perception_cognition',
     'source_dir': 'MME/data',
     'patterns': ['test-*.parquet'],
     'total': 2374,
     'kept': 2374,
     'shards': [594, 594, 593, 593],
     'image_dir': None}

    def compute_metrics(self, predictions, references):
        from evaluation.vqa.core.metrics import mme_scores
        return mme_scores(predictions, references['items'])

    def format_metrics(self, metrics):
        return f"| {self.definition['name']} | {metrics['perception']:.1f} / {metrics['cognition']:.1f} |"

    def summary_value(self, metrics):
        return {"MME-P": metrics["perception"], "MME-C": metrics["cognition"]}
