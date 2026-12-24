#!/usr/bin/env bash
# Bozkurt vLLM sunucusunu baslatir (tek GPU kurali: tek servis).
# Kullanim: scripts/bench_vllm_v2/serve.sh
# Ortam degiskenleri:
#   VLLM_VENV (varsayilan ~/venvs/vllm), PORT (8000), MODEL_DIR,
#   MAX_MODEL_LEN (2048), GPU_MEM_UTIL (0.3), SERVED_MODEL_NAME (bozkurt-50m)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VLLM_VENV="${VLLM_VENV:-$HOME/venvs/vllm}"
VLLM_BIN="$VLLM_VENV/bin/vllm"
MODEL_DIR="${MODEL_DIR:-$ROOT/checkpoints/bench_vllm_v2/bozkurt-50m-hf}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.3}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-bozkurt-50m}"
PORT="${PORT:-8000}"
PIDFILE="/tmp/vllm_bozkurt_v2.pid"
LOG="/tmp/vllm_bozkurt_v2.log"

if [ ! -x "$VLLM_BIN" ]; then
    echo "vLLM bulunamadi: $VLLM_BIN (VLLM_VENV ayarla)" >&2
    exit 1
fi
if [ ! -d "$MODEL_DIR" ]; then
    echo "Model dizini yok: $MODEL_DIR (once prepare_model.py)" >&2
    exit 1
fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "vLLM zaten calisiyor (PID $(cat "$PIDFILE")). Once stop.sh." >&2
    exit 1
fi
if pgrep -f "vllm serve .*bozkurt" >/dev/null; then
    echo "Baska bir Bozkurt vLLM sureci var; once onu kapat (pgrep -af 'vllm serve')." >&2
    exit 1
fi

cd "$ROOT"
nohup "$VLLM_BIN" serve "$MODEL_DIR" \
    --trust-remote-code \
    --skip-tokenizer-init \
    --max-model-len "$MAX_MODEL_LEN" \
    --dtype float32 \
    --no-enable-prefix-caching \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --port "$PORT" \
    > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo "vLLM baslatildi: PID $(cat "$PIDFILE"), model $SERVED_MODEL_NAME, port $PORT, log $LOG"

for _ in $(seq 1 180); do
    if curl -s -m 2 "http://localhost:$PORT/health" >/dev/null 2>&1; then
        echo "Sunucu hazir: http://localhost:$PORT"
        exit 0
    fi
    if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "vLLM sureci erken oldu; log:" >&2
        tail -30 "$LOG" >&2
        exit 1
    fi
    sleep 2
done
echo "Sunucu 360 sn icinde hazir olmadi; log: $LOG" >&2
exit 1
