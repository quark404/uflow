"""AI2D prepared-probe benchmark."""

from evaluation.vqa.core.base import MultipleChoiceBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('ai2d')
class Ai2dBenchmark(MultipleChoiceBenchmark):
    order = 7
    definition = {'name': 'AI2D',
     'split': 'test',
     'metric': 'letter_accuracy',
     'source_dir': 'ai2d/data',
     'patterns': ['test-*.parquet'],
     'total': 3088,
     'kept': 3084,
     'shards': [771, 771, 771, 771],
     'image_dir': None}
