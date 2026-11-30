#!/usr/bin/env bash
# Reproducible section 2 environment log. No placeholders for measured versions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/env.sh"
cd "$ROOT"
exec > >(tee env.log) 2>&1

echo "==== environment $(date -Is) ===="
echo "MODEL_PATH=$MODEL_PATH"
echo "SERVED_NAME=$SERVED_NAME"
echo "FRAMEWORK=$FRAMEWORK"
echo "IMAGE_NAME=$IMAGE_NAME"
echo "HARDWARE_TYPE=$HARDWARE_TYPE"
echo "TP=$TP EP=$EP PP=$PP"
echo "MAX_LEN=$MAX_LEN MAX_RUNNING_REQUESTS=$MAX_RUNNING_REQUESTS"
echo "MEM_FRAC=$MEM_FRAC"
echo "CHUNKED_PREFILL_SIZE=${CHUNKED_PREFILL_SIZE:-not_explicitly_set}"
echo "ROCBLAS_TENSILE_LIBPATH=$ROCBLAS_TENSILE_LIBPATH"
uname -a
echo "==== DTK ===="
for f in /opt/dtk/.info/rocm_version /opt/dtk/.info/version-dev /opt/dtk/.info/version-libs; do
  if [[ -s "$f" ]]; then echo "--- $f"; cat "$f"; echo; fi
done
if [[ -x /opt/dtk/bin/hipconfig ]]; then /opt/dtk/bin/hipconfig --version || true; fi
if [[ -x /opt/dtk/bin/hipcc ]]; then /opt/dtk/bin/hipcc --version | head -n 10 || true; fi
echo "==== GPU and Driver ===="
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi || true
elif [[ -x /opt/dtk/bin/rocm-smi ]]; then
  /opt/dtk/bin/rocm-smi || true
else
  echo "rocm-smi unavailable"
fi
echo "==== Actual Python versions ===="
"$PYTHON_BIN" - <<'PY'
import sys
from importlib import metadata
print("Python:",sys.version)
for name in ("sglang","torch","triton","transformers","tokenizers","aiter"):
    try: print(name+"=="+metadata.version(name))
    except metadata.PackageNotFoundError: print(name+": not installed")
try:
    import torch
    print("torch.version.hip",torch.version.hip)
    print("torch.version.cuda",torch.version.cuda)
except Exception as exc:
    print("torch import error",repr(exc))
PY
echo "==== Optimized C64 library ===="
find "$ROCBLAS_TENSILE_LIBPATH" -maxdepth 1 -type f -name '*.dat' | wc -l
for f in GemmGenerality_AI.dat GemmGeneralityAdd.dat; do
  sha256sum "$ROCBLAS_TENSILE_LIBPATH/$f"
done
if [[ -f verify.py ]]; then sha256sum verify.py; fi
echo "==== ready ===="
