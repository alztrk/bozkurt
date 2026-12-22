#!/usr/bin/env bash
# 150M checkpointlerini yerelde (RTX 3060, WSL vLLM) benchmark eder.
# A100 VM'e DOKUNMAZ: yalnizca HF aynasindaki yeni checkpointleri okur.
# Durdurma: /tmp/stop_per_ckpt dosyasi olustur.
set -u
VLLM_VENV="${VLLM_VENV:-$HOME/venvs/vllm}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
exec "$VLLM_VENV/bin/python" scripts/bench_vllm/per_checkpoint.py \
    --repo "${CKPT_REPO:-alztrk/bozkurt-150m-pretrain}" \
    --tag-prefix "${TAG_PREFIX:-150m}" \
    --work "${WORK_DIR:-checkpoints/bench_vllm/150m}" \
    --out "${OUT_DIR:-runs/bench_vllm/150m}" \
    --max-hours "${MAX_HOURS:-12}" \
    --poll-s "${POLL_S:-120}"
