#!/usr/bin/env bash
# OFFICIAL submission: 6 workloads x 2 rounds; round 1 warm-up, round 2 scored.
# No averaging. Never confuse output TOKEN COUNT with OUTPUT TOKEN THROUGHPUT.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/env.sh"
cd "$ROOT"

if ! curl --noproxy '*' -fsS --max-time 10 "http://$HOST:$PORT/health" >/dev/null; then
  echo "[bench] ERROR: SGLang service not healthy" >&2; exit 3
fi
# Probe without importing/executing benchmark code as a side effect.
if "$PYTHON_BIN" -c 'import importlib.util; assert importlib.util.find_spec("sglang.bench_serving")' >/dev/null 2>&1; then
  BENCH_MODULE=sglang.bench_serving
elif "$PYTHON_BIN" -c 'import importlib.util; assert importlib.util.find_spec("sglang.benchmark.serving")' >/dev/null 2>&1; then
  BENCH_MODULE=sglang.benchmark.serving
else
  echo "[bench] ERROR: SGLang serving benchmark module unavailable" >&2; exit 4
fi
[[ "${BENCH_MODE:-text}" == text ]] || {
  echo "[bench] ERROR: this model's official text benchmark requires BENCH_MODE=text" >&2; exit 4;
}

mkdir -p bench/runs
STAMP="$(date +%Y%m%d_%H%M%S)_$$"
RUN="$ROOT/bench/runs/$STAMP"
mkdir "$RUN"
mkdir "$RUN/raw"
printf '%s\n' "$RUN" > bench/latest_run.txt
{
  echo "time=$(date -Is)"
  echo "framework=$FRAMEWORK"
  echo "model=$SERVED_NAME"
  echo "bench_module=$BENCH_MODULE"
  echo "ROCBLAS_TENSILE_LIBPATH=$ROCBLAS_TENSILE_LIBPATH"
  echo "mem_frac=$MEM_FRAC"
  echo "chunked_prefill_size=${CHUNKED_PREFILL_SIZE:-not_explicitly_set}"
  echo "total_cases=6"
  echo "rounds=2"
  echo "scored_round=2"
  echo "random_range_ratio=1 seed=1"
  sha256sum "$ROCBLAS_TENSILE_LIBPATH/GemmGenerality_AI.dat" \
             "$ROCBLAS_TENSILE_LIBPATH/GemmGeneralityAdd.dat"
} > "$RUN/environment.txt"

FAILED=0
for ILEN in 4096 16384; do
  for C in 1 8 64; do
    N=$(( C * 2 > 8 ? C * 2 : 8 ))
    for R in 1 2; do
      TAG="round${R}_${ILEN}_1024_c${C}"
      echo "[bench] START $TAG (concurrency=$C, prompts=$N)"
      if "$PYTHON_BIN" -m "$BENCH_MODULE" \
        --backend sglang --host "$HOST" --port "$PORT" \
        --model "$SERVED_NAME" --tokenizer "$MODEL_PATH" \
        --dataset-name random-ids \
        --random-input-len "$ILEN" --random-output-len 1024 \
        --random-range-ratio 1 --max-concurrency "$C" \
        --num-prompts "$N" --seed 1 \
        --output-file "$RUN/raw/$TAG.jsonl" \
        > "$RUN/$TAG.log" 2>&1; then
        grep -E 'Successful requests:|Output token throughput|Mean TTFT|Mean TPOT' \
          "$RUN/$TAG.log" || true
        echo "[bench] DONE $TAG"
      else
        echo "[bench] FAIL $TAG (see $RUN/$TAG.log)" >&2
        FAILED=$((FAILED+1))
      fi
    done
  done
done

# Parse logs and raw SGLang records, publish ONLY when every one of 12 runs is valid.
"$PYTHON_BIN" - "$ROOT" "$RUN" <<'PY_SUMMARY'
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

repo=Path(sys.argv[1]).resolve()
run=Path(sys.argv[2]).resolve()
bench=repo/"bench"
cases=[(il,c,max(8,2*c)) for il in (4096,16384) for c in (1,8,64)]

def read_json_records(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("missing/empty raw benchmark output: "+str(path))
    data=path.read_text(encoding="utf-8")
    try:
        obj=json.loads(data)
        if isinstance(obj,dict): return [obj]
        if isinstance(obj,list): return [x for x in obj if isinstance(x,dict)]
    except json.JSONDecodeError:
        pass
    records=[]
    for i,line in enumerate(data.splitlines(),1):
        if not line.strip(): continue
        try: x=json.loads(line)
        except json.JSONDecodeError as err:
            raise ValueError(f"bad JSON {path}:{i}: {err}")
        if isinstance(x,dict):records.append(x)
    return records

def parse(stdout,field,pattern,required=False):
    m=re.search(pattern,stdout,re.I)
    if not m:
        if required: raise ValueError("missing stdout field: "+field)
        return None
    return int(m.group(1)) if field=="completed" else float(m.group(1))

patterns={
    "completed":r"Successful requests:\s*(\d+)",
    "output_throughput":r"Output token throughput\s*\(tok/s\):\s*([0-9.]+)",
    "request_throughput":r"Request throughput\s*\(req/s\):\s*([0-9.]+)",
    "total_throughput":r"Total token throughput\s*\(tok/s\):\s*([0-9.]+)",
    "mean_ttft_ms":r"Mean TTFT\s*\(ms\):\s*([0-9.]+)",
    "p99_ttft_ms":r"P99 TTFT\s*\(ms\):\s*([0-9.]+)",
    "mean_tpot_ms":r"Mean TPOT\s*\(ms\):\s*([0-9.]+)",
    "p99_tpot_ms":r"P99 TPOT\s*\(ms\):\s*([0-9.]+)",
    "mean_e2e_latency_ms":r"Mean E2E Latency\s*\(ms\):\s*([0-9.]+)",
}
def read_one(il,c,n,rnd):
    tag=f"round{rnd}_{il}_1024_c{c}"
    log=run/(tag+".log")
    raw=run/"raw"/(tag+".jsonl")
    if not log.is_file():raise ValueError(tag+": missing stdout log")
    text=log.read_text(encoding="utf-8",errors="replace")
    values={}
    for k,pattern in patterns.items():
        x=parse(text,k,pattern,required=k in (
            "completed","output_throughput","mean_ttft_ms","mean_tpot_ms"))
        if x is not None:values[k]=x
    if values["completed"]!=n:
        raise ValueError(f"{tag}: successful requests={values['completed']}, expected {n}")
    raw_rows=read_json_records(raw)
    if not raw_rows: raise ValueError(tag+": no metric object in raw JSONL")
    # Preserve other SGLang metrics, but use stdout for the scored throughput.
    primary=next((v for v in reversed(raw_rows) if "output_throughput" in v),raw_rows[-1])
    if isinstance(primary.get("output_throughput"),(int,float)):
        rv=float(primary["output_throughput"])
        sv=values["output_throughput"]
        if abs(rv-sv)>max(.10,sv*.001):
            raise ValueError(f"{tag}: JSONL output_throughput={rv} conflicts with stdout={sv}")
    obj=dict(primary)
    obj.update(values)
    for k,x in (("random_input_len",il),("random_output_len",1024),("max_concurrency",c)):
        if k in obj and obj[k] is not None and int(obj[k])!=x:
            raise ValueError(f"{tag}: raw {k}={obj[k]} differs from expected {x}")
        obj[k]=x
    obj["benchmark_round"]=rnd
    obj["benchmark_tag"]=tag
    obj["num_prompts_requested"]=n
    return obj

rows={1:[],2:[]}
errors=[]
for il,c,n in cases:
    for rnd in (1,2):
        try: rows[rnd].append(read_one(il,c,n,rnd))
        except (ValueError,OSError) as exc:errors.append(str(exc))
if errors:
    (run/"ERRORS.txt").write_text("\n".join(errors)+"\n",encoding="utf-8")
    for msg in errors:print("[summary] ERROR:",msg,file=sys.stderr)
    print("[summary] ABORT: no official six-case summary was published.",file=sys.stderr)
    sys.exit(2)

for rnd in (1,2):
    with (run/f"round{rnd}.jsonl").open("w",encoding="utf-8") as f:
        for row in rows[rnd]:
            f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
cols=["random_input_len","random_output_len","max_concurrency","completed",
      "duration","request_throughput","output_throughput","total_throughput",
      "mean_ttft_ms","p99_ttft_ms","mean_tpot_ms","p99_tpot_ms","mean_e2e_latency_ms"]
lines=[
  "# C64 / mem=0.90 · OFFICIAL ROUND 2",
  "",
  "首轮预热，**只采用第二轮**；无跨轮平均，所有数值取自本次真实压测。",
  "",
  "| "+" | ".join(cols)+" |",
  "| "+" | ".join("---" for _ in cols)+" |"
]
for row in rows[2]:
    cells=[]
    for col in cols:
        v=row.get(col,"-")
        cells.append(f"{v:.2f}" if isinstance(v,float) else str(v))
    lines.append("| "+" | ".join(cells)+" |")
(run/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

# Root official paths; archive old artifacts before replacing anything.
existing=[bench/"round1.jsonl",bench/"round2.jsonl",bench/"summary.md"]
existing += [bench/f"round{rnd}_{il}_1024_c{c}.log" for il,c,_ in cases for rnd in (1,2)]
old=[p for p in existing if p.is_file()]
if old:
    archive=bench/"archive"/(datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+run.name)
    archive.mkdir(parents=True,exist_ok=False)
    for file in old:shutil.copy2(file,archive/file.name)
for name in ("round1.jsonl","round2.jsonl","summary.md"):
    shutil.copy2(run/name,bench/name)
for il,c,_ in cases:
    for rnd in (1,2):
        log=f"round{rnd}_{il}_1024_c{c}.log"
        shutil.copy2(run/log,bench/log)
print("[summary] SIX OFFICIAL ROUND 2 RESULTS (output tok/s):")
for r in rows[2]:
    print(f"  input={r['random_input_len']:5d} C={r['max_concurrency']:2d} "
          f"prompts={r['num_prompts_requested']:3d} "
          f"tok/s={r['output_throughput']:.2f} "
          f"TTFT={r['mean_ttft_ms']:.2f}ms TPOT={r['mean_tpot_ms']:.2f}ms")
print("[summary] bench/round1.jsonl, bench/round2.jsonl, bench/summary.md")
PY_SUMMARY
STATUS=$?
echo "[bench] Full run logs and raw JSONL: $RUN"
if (( FAILED>0 || STATUS!=0 )); then
  echo "[bench] FAILED or incomplete. Do not submit an earlier summary as this run's scores." >&2
  exit 1
fi
echo "[bench] SUCCESS: 6 cases x 2 rounds. Official scores = round 2 only."
