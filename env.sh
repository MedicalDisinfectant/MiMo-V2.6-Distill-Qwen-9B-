#!/usr/bin/env bash
# MiMo-V2.6-Distill-Qwen-9B | BW1000 | SGLang | C64 tuned library
# Read by run.sh/env_check.sh/smoke.sh/bench.sh from this repository.
SUBMISSION_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SUBMISSION_ROOT
export MODEL_PATH="${MODEL_PATH:-/MiMo-V2.6-Distill-Qwen-9B}"
export SERVED_NAME="${SERVED_NAME:-mimo-v2.6-9b}"
export IMAGE_NAME="${IMAGE_NAME:-FILL_OFFICIAL_IMAGE_REFERENCE}"
export FRAMEWORK=sglang
export HARDWARE_TYPE=BW1000
export TP="${TP:-1}"
export EP="${EP:-1}"
export PP="${PP:-1}"
export MAX_LEN="${MAX_LEN:-20480}"
export MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
export MEM_FRAC="${MEM_FRAC:-0.90}"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-30000}"
export LOAD_TIMEOUT="${LOAD_TIMEOUT:-1200}"
export PYTHON_BIN="${PYTHON_BIN:-python3}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
# Keep original historical launch convention: NO explicit chunk flag.
export CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-}"
# Only one selected optimization library for C1/C8/C64 workloads.
export ROCBLAS_TENSILE_LIBPATH="$SUBMISSION_ROOT/patches/rocblas_tuned_library_c64_17method/library_gpu5"
# Applies optional patches/*.patch against this source directory, if any.
export PATCH_ROOT="${PATCH_ROOT:-}"
export EXTRA_ARGS="${EXTRA_ARGS:-}"
export SGLANG_USE_LIGHTOP=1
export SGLANG_KV_LAYOUT_DCU_FA=0
export SGLANG_USE_AITER_FP8_ASM_MOE=1
export SGLANG_USE_TRITON_EXTEND_FROM_AITER=1
export SGLANG_ROCM_FUSED_DECODE_MLA=0
