# Project Instructions

- Put 5090-specific submission settings, launch scripts, experiment recipes and documentation under `training_submit/5090/`, alongside `training_submit/H20/`; create subdirectories there as needed, not under `submit_config/`, at repository root or under general configs.
- Keep reusable training implementation in `juice/` and regression tests in `tests/`.
- Preserve historical experiment outputs and frozen submission snapshots; do not rewrite their paths during reorganizations.
- Do not create or update `.planning` files; preserve existing historical planning files without further writes.
