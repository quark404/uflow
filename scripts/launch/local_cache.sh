#!/usr/bin/env bash
# Shared local compilation caches; an explicitly supplied cache path remains supported.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/uflow-scratch/cache/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/uflow-scratch/cache/triton}"
mkdir -p -- "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
