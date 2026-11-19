"""RealWorldQA prepared-probe benchmark."""

from evaluation.vqa.core.base import MultipleChoiceBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('realworldqa')
class RealworldqaBenchmark(MultipleChoiceBenchmark):
    order = 10
    definition = {'name': 'RealWorldQA',
     'split': 'test, multiple choice',
     'metric': 'letter_accuracy',
     'source_dir': 'RealWorldQA/data',
     'patterns': ['test-*.parquet'],
     'total': 765,
     'kept': 427,
     'shards': [107, 107, 107, 106],
     'image_dir': None}
