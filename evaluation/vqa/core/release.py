"""Run published JUICE safetensors using its own joint-QA sampler."""

import torch

from juice.model.inference import decode_text_states
from juice.model.pipeline import HEAD_CHUNK, JuicePipeline, precision
from juice.model.representations import TEXT_CANVAS, load_image
from juice.model.heads import ParallelTextHead


def validate_release_weights(config, weights):
    published = config['source']['weights']
    if published != weights:
        raise ValueError(f"release contains only {published} weights, not {weights}")


class ReleasePolicy:
    def __init__(self, pipe, *, weights, steps, seed, cfg_scale):
        self.pipe = pipe
        self.steps = steps
        self.generator = torch.Generator().manual_seed(seed)
        defaults = pipe.defaults['answer']
        self.cfg_scale = defaults['cfg_scale'] if cfg_scale is None else cfg_scale
        self.vqa_metadata = {
            'protocol': 'juice_pre_joint_qa_v1',
            'answer_start': 'question_prefix',
            'answer_window': defaults['answer_window'],
            'text_canvas': pipe.config.get('text_canvas', TEXT_CANVAS),
            'cfg_scale': self.cfg_scale,
            'precision': defaults['precision'] if pipe.device.type == 'cuda' else 'fp32',
            'release_step': pipe.config['source'].get('step'),
        }

    @classmethod
    def from_folder(cls, folder, *, text_head, device, weights, steps, seed, cfg_scale, frozen_components=None):
        options = {} if frozen_components is None else {"frozen_components": frozen_components}
        pipe = JuicePipeline.from_pretrained(folder, device=device, **options)
        validate_release_weights(pipe.config, weights)
        pipe._text_head = (frozen_components.head(text_head) if frozen_components is not None else
                           ParallelTextHead.from_folder(text_head).to(device).eval().requires_grad_(False))
        return cls(pipe, weights=weights, steps=steps, seed=seed, cfg_scale=cfg_scale)

    @torch.inference_mode()
    def answer(self, images, questions, *, diagnostics=None, question_seeds=None, eval_text_canvas=None):
        pipe = self.pipe
        prefixes = [pipe.question_ids(question) for question in questions]
        spans = [len(prefix) for prefix in prefixes]
        pixels = torch.stack([load_image(image) for image in images])
        generator = (self.generator if question_seeds is None else
                     [torch.Generator().manual_seed(seed) for seed in question_seeds])
        states = pipe.answer_states(pixels, prefixes, generator, steps=self.steps, cfg_scale=self.cfg_scale,
                                    eval_text_canvas=eval_text_canvas)
        if diagnostics is None:
            return pipe.read_answers(states, spans)
        answers = []
        with precision(pipe.defaults['answer']['precision']):
            for start in range(0, len(states), HEAD_CHUNK):
                chunk = states[start:start + HEAD_CHUNK].to(torch.float16)
                with torch.autocast(pipe.device.type, dtype=torch.bfloat16, enabled=pipe.device.type == 'cuda'):
                    logits = pipe.text_head(chunk).float()
                answers.extend(decode_text_states(chunk, logits, pipe.text, self.vqa_metadata['answer_window'],
                                                  diagnostics, spans=spans[start:start + HEAD_CHUNK]))
        return answers
