"""OK-VQA prepared-probe benchmark."""

from evaluation.vqa.core.base import ShortAnswerBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('okvqa')
class OkvqaBenchmark(ShortAnswerBenchmark):
    order = 1
    definition = {'name': 'OK-VQA',
     'split': 'val2014',
     'metric': 'vqa_soft_accuracy',
     'source_dir': 'OK-VQA/data',
     'patterns': ['val2014-*.parquet'],
     'total': 5046,
     'kept': 5028,
     'shards': [1257, 1257, 1257, 1257],
     'image_dir': 'coco/val2014'}
