# Agent Guidance Index

This directory contains durable instructions for uflow. `AGENTS.md` is the
repository entry point; load only the additional instructions relevant to the
task. Adapt HWM's routing style, not its project-specific names or interfaces.

## Required Reads

- **Every change:** [engineering](instructions/engineering.md) (code & contracts) and [runtime](instructions/runtime.md) (storage, permissions & hardware defaults).
- **Git & repository hygiene:** [git](instructions/git.md).
- **Cluster submission, packaging, or job monitoring:** [cluster](instructions/cluster.md).
- **Dataset registration, conversion, loading, normalization, or publication:** [data](instructions/data.md).
- **Large-scale training dataset recipe revisions:** [training data versions](instructions/training-data-versions.md).
- **Tests, integration checks, or performance measurements:** [testing](instructions/testing.md).
- **Simulation or VQA evaluation and result reporting:** [evaluation](instructions/evaluation.md).
- **VL2V or VA2V image generation:** [trajectory-vision](instructions/trajectory-vision.md); save generated examples under `examples/.vision/`.
- **Architecture and ownership:** [project layout](../docs/layout.md); use [architecture](../docs/architecture.md) for model and training behavior.

## Analysis Skills

- [debug](../.codex/skills/debug/SKILL.md): investigate a specific failure.
- [tensorboard](../.codex/skills/tensorboard/SKILL.md): find and read metrics.
- [results-analysis](../.codex/skills/results-analysis/SKILL.md): report V/L/A training and validation losses while plotting all recorded scalar trends.

Reports are written in Chinese under the ignored `docs/.report/` directory.
Keep instructions in English, concise, and specific to uflow. Update this index
when shared guidance moves; do not turn it into an experiment log.