"""MMBench prepared-probe benchmark."""

from evaluation.vqa.core.base import MultipleChoiceBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('mmbench')
class MmbenchBenchmark(MultipleChoiceBenchmark):
    order = 6
    definition = {'name': 'MMBench',
     'split': 'dev English',
     'metric': 'letter_accuracy',
     'source_dir': 'MMBench/en',
     'patterns': ['dev-*.parquet'],
     'total': 4329,
     'kept': 3837,
     'shards': [960, 959, 959, 959],
     'image_dir': None}
