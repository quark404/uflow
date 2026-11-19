"""POPE prepared-probe benchmark."""

from evaluation.vqa.core.base import ShortAnswerBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('pope')
class PopeBenchmark(ShortAnswerBenchmark):
    order = 3
    definition = {'name': 'POPE',
     'split': 'COCO random/popular/adversarial',
     'metric': 'accuracy',
     'source_dir': 'POPE/output/coco',
     'patterns': ['coco_pope_random.json', 'coco_pope_popular.json', 'coco_pope_adversarial.json'],
     'total': 9000,
     'kept': 9000,
     'shards': [2250, 2250, 2250, 2250],
     'image_dir': 'coco/val2014'}

    def compute_metrics(self, predictions, references):
        from evaluation.vqa.core.metrics import pope_metrics
        result = super().compute_metrics(predictions, references)
        result['pope'] = pope_metrics(predictions, references['annotations'])
        return result
