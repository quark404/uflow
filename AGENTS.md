# Project Instructions

Read and follow `.agent/README.md` and its two instruction files before edits.
Project architecture is defined in `docs/layout.md`; do not copy HWM branding.

- Keep VQA and caption code under `juice/dataloader/vqa/` and `scripts/data/vqa/`.
- Keep `data/` implementation-free and regression tests grouped by subsystem.
- Do not alter training semantics, action/state normalization or checkpoint contracts during cleanup.
- Existing bucket objects are read-only; preserve checkpoints, historical outputs and frozen snapshots.
- Do not create `.planning` files, compatibility wrappers or speculative fallback paths.
- Validate external/configuration boundaries once; trust validated internal inputs.
- Before injecting a dataset, follow the LMDB conversion/publication contract in `.agent/instructions/runtime.md`.
