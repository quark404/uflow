"""MMMU prepared-probe benchmark."""

from evaluation.vqa.core.base import MultipleChoiceBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('mmmu')
class MmmuBenchmark(MultipleChoiceBenchmark):
    order = 8
    definition = {'name': 'MMMU',
     'split': 'validation, 30 subjects',
     'metric': 'letter_accuracy',
     'source_dir': 'MMMU',
     'patterns': ['*/validation-*.parquet'],
     'total': 900,
     'kept': 622,
     'shards': [156, 156, 155, 155],
     'image_dir': None}
