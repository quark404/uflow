"""VizWiz prepared-probe benchmark."""

from evaluation.vqa.core.base import ShortAnswerBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('vizwiz')
class VizwizBenchmark(ShortAnswerBenchmark):
    order = 2
    definition = {'name': 'VizWiz',
     'split': 'val',
     'metric': 'vqa_soft_accuracy',
     'source_dir': 'VizWiz-VQA/data',
     'patterns': ['val-*.parquet'],
     'total': 4319,
     'kept': 4272,
     'shards': [1068, 1068, 1068, 1068],
     'image_dir': None}
