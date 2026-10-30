"""Shared configuration overrides for training command-line entrypoints."""

import yaml


def parse_config_overrides(items: list[str]) -> dict:
    overrides = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key or key.strip() != key:
            raise SystemExit(f"--set needs KEY=VALUE, got {item!r}")
        try:
            overrides[key] = yaml.safe_load(value)
        except yaml.YAMLError as error:
            raise SystemExit(f"--set has invalid YAML for {key!r}: {error}") from error
    return overrides
