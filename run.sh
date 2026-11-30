#!/usr/bin/env bash
# Official start: optional extra dependencies -> sorted patches -> SGLang -> health.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/env.sh"
cd "$ROOT"
LIB="$ROCBLAS_TENSILE_LIBPATH"

[[ -d "$MODEL_PATH" ]] || { echo "[run] ERROR: MODEL_PATH not found: $MODEL_PATH" >&2; exit 2; }
[[ -s "$LIB/GemmGenerality_AI.dat" && -s "$LIB/GemmGeneralityAdd.dat" ]] || {
  echo "[run] ERROR: selected C64 optimization library incomplete: $LIB" >&2; exit 3;
}
DAT_COUNT=$(find "$LIB" -maxdepth 1 -type f -name '*.dat' | wc -l)
CODE_COUNT=$(find "$LIB" -maxdepth 1 -type f \( -name '*.hsaco' -o -name '*.co' \) | wc -l)
(( DAT_COUNT >= 100 && CODE_COUNT >= 1 )) || {
  echo "[run] ERROR: library DAT=$DAT_COUNT CODE=$CODE_COUNT; expected full copy" >&2; exit 3;
}
# Validate both optimized binary indices when source provenance is available.
if [[ -f "$(dirname "$LIB")/core_sha256.txt" ]]; then
  (cd "$LIB" && sha256sum -c ../core_sha256.txt) || {
    echo "[run] ERROR: optimized DAT SHA256 mismatch" >&2; exit 4;
  }
fi
if [[ -s requirements-extra.txt ]]; then
  "$PYTHON_BIN" -m pip install --no-deps -r requirements-extra.txt
fi
shopt -s nullglob
patches=(patches/*.patch)
shopt -u nullglob
if (( ${#patches[@]} )); then
  if [[ -z "$PATCH_ROOT" ]]; then
    PATCH_ROOT="$("$PYTHON_BIN" - <<'PY'
from pathlib import Path
import sglang
print(Path(sglang.__file__).resolve().parent.parent)
PY
)"
  fi
  [[ -d "$PATCH_ROOT" ]] || { echo "[run] ERROR: PATCH_ROOT=$PATCH_ROOT not found" >&2; exit 4; }
  for f in "${patches[@]}"; do
    if patch -p1 -R -f -s --dry-run -d "$PATCH_ROOT" < "$f" >/dev/null 2>&1; then
      echo "[run] already patched: $f"
    elif patch -p1 -f -s --dry-run -d "$PATCH_ROOT" < "$f" >/dev/null 2>&1; then
      patch -p1 -f -s -d "$PATCH_ROOT" < "$f"
      echo "[run] applied patch: $f"
    else
      echo "[run] ERROR: patch not applicable: $f" >&2
      exit 4
    fi
  done
fi

"$PYTHON_BIN" - "$HOST" "$PORT" <<'PY'
import socket,sys
with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
    try: sock.bind((sys.argv[1],int(sys.argv[2])))
    except OSError: raise SystemExit("[run] ERROR: port occupied; stop the previous service before starting the selected C64 library")
PY

export LD_LIBRARY_PATH="/opt/hyhal/lib:/opt/hyhal/lib64:/opt/dtk/.hyhal/hsa/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/rocm_smi/lib:/opt/dtk/lib:/opt/dtk/lib64:/opt/dtk/hip/lib:/opt/dtk/llvm/lib:/opt/dtk/dcc/gcvm/lib:/opt/dtk/dushmem/lib:/opt/dtk/opencl/lib:/usr/local/lib:/usr/local/lib/python3.10/dist-packages/lightop/lib:${LD_LIBRARY_PATH:-}"
unset ROCBLAS_LAYER ROCBLAS_LOG_BENCH_PATH ROCBLAS_LOG_TRACE_PATH ROCBLAS_LOG_PROFILE_PATH

CMD=("$PYTHON_BIN" -u -m sglang.launch_server
  --model-path "$MODEL_PATH"
  --served-model-name "$SERVED_NAME"
  --tp-size "$TP"
  --context-length "$MAX_LEN"
  --mem-fraction-static "$MEM_FRAC"
  --max-running-requests "$MAX_RUNNING_REQUESTS"
  --host "$HOST" --port "$PORT"
  --trust-remote-code --attention-backend triton
)
if [[ "$CHUNKED_PREFILL_SIZE" != "" ]]; then CMD+=(--chunked-prefill-size "$CHUNKED_PREFILL_SIZE"); fi
if (( EP > 1 )); then CMD+=(--ep-size "$EP"); fi
if (( PP > 1 )); then CMD+=(--pp-size "$PP"); fi
if [[ -n "$EXTRA_ARGS" ]]; then
  # EXTRA_ARGS allows simple whitespace-delimited flags; no shell evaluation.
  read -r -a EXTRA_ARRAY <<< "$EXTRA_ARGS"
  CMD+=("${EXTRA_ARRAY[@]}")
fi

{
  echo "==== MiMo9B C64 submission $(date -Is) ===="
  printf 'ROCBLAS_TENSILE_LIBPATH=%s\nMEM_FRAC=%s\n' "$ROCBLAS_TENSILE_LIBPATH" "$MEM_FRAC"
  echo "CHUNKED_PREFILL_SIZE=${CHUNKED_PREFILL_SIZE:-not_explicitly_set}"
  printf 'COMMAND:'; printf ' %q' "${CMD[@]}"; echo
  echo "==== SGLang output ===="
} > server.log

echo "[run] model=$SERVED_NAME C64 library=$LIB mem=$MEM_FRAC"
nohup "${CMD[@]}" >> server.log 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > server.pid
START=$(date +%s)
while true; do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "[run] ERROR: model process exited; tail of server.log:" >&2
    tail -n 60 server.log >&2 || true
    exit 5
  fi
  if curl --noproxy '*' -fsS --max-time 5 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "[run] HEALTHY server_pid=$PID"
    exit 0
  fi
  ELAPSED=$(( $(date +%s) - START ))
  if (( ELAPSED >= LOAD_TIMEOUT )); then
    echo "[run] ERROR: health still unavailable after ${ELAPSED}s; process retained for inspection" >&2
    tail -n 50 server.log >&2 || true
    exit 6
  fi
  sleep 5
done
