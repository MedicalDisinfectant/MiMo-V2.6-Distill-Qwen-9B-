#!/usr/bin/env bash
# Smoke: health, model listing, single-turn, multi-turn, SSE streaming.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/env.sh"
cd "$ROOT"
exec > >(tee smoke.log) 2>&1
URL="http://$HOST:$PORT"
CURL=(curl --noproxy '*' -sSf --max-time 300)
echo "==== smoke $(date -Is) ===="
echo "== /health"
"${CURL[@]}" -o /dev/null -w 'HTTP %{http_code}\n' "$URL/health"
echo "== /v1/models"
MODELS="$("${CURL[@]}" "$URL/v1/models")"
printf '%s\n' "$MODELS"
printf '%s\n' "$MODELS" | "$PYTHON_BIN" -c '
import json,sys
v=json.load(sys.stdin)
assert isinstance(v.get("data"),list) and v["data"],"empty /v1/models"
'
chat() {
  local messages="$1" streamed="$2" payload result
  payload="$("$PYTHON_BIN" - "$SERVED_NAME" "$messages" "$streamed" <<'PY'
import json,sys
print(json.dumps({"model":sys.argv[1],
                  "messages":json.loads(sys.argv[2]),
                  "temperature":0,
                  "max_tokens":256,
                  "stream":sys.argv[3]=="true"},ensure_ascii=False))
PY
)"
  result="$("${CURL[@]}" -N "$URL/v1/chat/completions" \
    -H "Content-Type: application/json" --data-binary "$payload")"
  if [[ "$streamed" == true ]]; then
    printf '%s\n' "$result" | tail -n 8
    printf '%s\n' "$result" | grep -Fq 'data: [DONE]' || {
      echo "[smoke] ERROR: SSE stream did not terminate with data: [DONE]" >&2; return 3;
    }
  else
    printf '%s\n' "$result"
    printf '%s\n' "$result" | "$PYTHON_BIN" -c '
import sys,json
v=json.load(sys.stdin)
assert isinstance(v.get("choices"),list) and v["choices"],"No generated choices"
assert isinstance(v["choices"][0].get("message"),dict),"No generated message"
'
  fi
}
echo "== 单轮问答"
chat '[{"role":"user","content":"用一句话介绍国产异构加速器。"}]' false
echo "== 多轮问答"
chat '[{"role":"user","content":"我叫小海。"},{"role":"assistant","content":"你好，小海！"},{"role":"user","content":"我叫什么名字？"}]' false
echo "== 流式问答"
chat '[{"role":"user","content":"用一句话介绍国产异构加速器。"}]' true
echo "[smoke] PASS"
