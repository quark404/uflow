"""General VQA inference and official-protocol scoring, without simulators."""

INFERENCE_IDENTITY_FIELDS = (
    "checkpoint", "weight_variant", "text_head", "model_adapter", "protocol", "steps", "seed", "batch",
    "cfg_scale", "precision", "text_policy", "text_canvas", "answer_window", "t5_dir", "vision_dir",
    "append_short_answer",
)


def inference_identity(metadata):
    return tuple(metadata.get(field) for field in INFERENCE_IDENTITY_FIELDS)
