"""ScienceQA-IMG prepared-probe benchmark."""

from evaluation.vqa.core.base import MultipleChoiceBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('scienceqa_img')
class ScienceqaImgBenchmark(MultipleChoiceBenchmark):
    order = 9
    definition = {'name': 'ScienceQA-IMG',
     'split': 'test, image questions',
     'metric': 'letter_accuracy',
     'source_dir': 'ScienceQA/ScienceQA-IMG',
     'patterns': ['test-*.parquet'],
     'total': 2017,
     'kept': 1714,
     'shards': [429, 429, 428, 428],
     'image_dir': None}
