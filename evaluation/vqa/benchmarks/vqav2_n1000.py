"""VQAv2 n1000 prepared-probe benchmark."""

from evaluation.vqa.core.base import ShortAnswerBenchmark
from evaluation.vqa.core.registry import register_benchmark


@register_benchmark('vqav2_n1000')
class Vqav2N1000Benchmark(ShortAnswerBenchmark):
    order = 0
    definition = {'name': 'VQAv2 n1000',
     'split': 'val2014 fixed n1000',
     'metric': 'vqa_soft_accuracy',
     'source_dir': 'vqav2',
     'patterns': ['v2_OpenEnded_mscoco_val2014_questions.json',
                  'v2_mscoco_val2014_annotations.json'],
     'total': 1000,
     'kept': 1000,
     'shards': [1000],
     'image_dir': 'coco/val2014'}

    def format_prompt(self, sample, *, append_short_answer=False):
        from juice.model.pipeline import SHORT_ANSWER

        question = sample['question'].rstrip()
        while question.endswith(SHORT_ANSWER):
            question = question.removesuffix(SHORT_ANSWER).rstrip()
        return f'{question} {SHORT_ANSWER}' if append_short_answer else question
