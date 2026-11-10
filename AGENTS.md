# Project Instructions

- Put 5090-specific submission settings, launch scripts, experiment recipes and documentation under `training_submit/5090/`, alongside `training_submit/H20/`; create subdirectories there as needed, not under `submit_config/`, at repository root or under general configs.
- Keep reusable training implementation in `juice/` and regression tests in `tests/`.
- Preserve historical experiment outputs and frozen submission snapshots; do not rewrite their paths during reorganizations.
- Keep all checkpoints during cleanup. Deleting checkpoint weights requires a separate explicit request identifying the checkpoints to remove.
- Do not create or update `.planning` files; preserve existing historical planning files without further writes.
- Keep validation at the owning configuration or external-data boundary; internal functions trust that contract instead of repeating checks or supplying defaults for required fields.
- Keep `raise ValueError` sparse: use native exceptions for ordinary lookup/type/shape failures, consolidate related boundary checks, and avoid per-function defensive guards or rechecking validated inputs. Retain checks that prevent invalid training data, semantic corruption, or data loss.
- Use the supported path directly. Do not add speculative compatibility fallbacks, silent error recovery, or blanket exception handlers. Consolidate essential checks for train/validation isolation, action/state semantics, normalization, checkpoint compatibility, and safe writes at module boundaries rather than repeating them in each function.
