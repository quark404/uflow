"""GQA prepared-probe benchmark."""

from evaluation.vqa.core.base import ShortAnswerBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('gqa')
class GqaBenchmark(ShortAnswerBenchmark):
    order = 5
    definition = {'name': 'GQA',
     'split': 'testdev-balanced',
     'metric': 'accuracy',
     'source_dir': 'GQA',
     'patterns': ['testdev_balanced_instructions/*.parquet', 'testdev_balanced_images/*.parquet'],
     'total': 12578,
     'kept': 12578,
     'shards': [3145, 3145, 3144, 3144],
     'image_dir': None}
