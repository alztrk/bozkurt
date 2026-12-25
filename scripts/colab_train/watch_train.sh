#!/usr/bin/env bash
# Egitim ve cikti izleme — birlesik giris noktasi.
#
# vm    : VM'deki egitim surecini izler (eski colab_train/watch_mid.py).
#         Her poll'da vm_status.py'nin JSON cikisini yazar; egitim bitince
#         (done) ya da surec olunce (running=false) cikar.
# bench : HF aynasindaki yeni checkpoint'leri yerelde (RTX 3060, WSL vLLM)
#         bench_vllm_v2 ile puanlar (eski bench_vllm/watch_150m.sh).
#         A100 VM'e dokunmaz; yalnizca HF aynasini okur. Her checkpoint
#         sonrasinda summarize_checkpoints.py tablosunu yeniler.
#
# Kullanim (WSL icinde):
#   bash scripts/colab_train/watch_train.sh vm
#   bash scripts/colab_train/watch_train.sh bench
#
# Ortam degiskenleri:
#   vm modu    : SESSION (a100-web), POLL_S (60), MAX_MINUTES (60),
#                VM_REPO (/content/bozkurt)
#   bench modu : CKPT_REPO (alztrk/bozkurt-50m-mid-v2), MAX_HOURS (6),
#                POLL_S (120), VLLM_VENV (~/venvs/vllm)
#
# bench durdurma: /tmp/stop_per_ckpt dosyasi olustur ya da MAX_HOURS dolsun.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-vm}"

# ------------------------------------------------------------------- vm modu

watch_vm() {
    local session="${SESSION:-a100-web}"
    local poll="${POLL_S:-60}"
    local max_minutes="${MAX_MINUTES:-60}"
    local remote="${VM_REPO:-/content/bozkurt}/scripts/colab_train/vm_status.py"
    local i=0
    while (( i < max_minutes )); do
        local out
        out=$(colab ssh -s "$session" -- python3 "$remote" 2>/dev/null | tail -1)
        if [[ -z "$out" ]]; then
            echo "[$(date +%H:%M:%S)] VM yanit vermiyor (oturum kapali olabilir)"
        else
            echo "[$(date +%H:%M:%S)] $out"
            case "$out" in
                *'"done": true'*)
                    echo "SONUC: EGITIM TAMAMLANDI"
                    return 0
                    ;;
                *'"running": false'*)
                    echo "SONUC: SUREC YOK — needs_relaunch alanina bakin"
                    return 1
                    ;;
            esac
        fi
        sleep "$poll"
        i=$(( i + 1 ))
    done
    echo "SONUC: ZAMAN ASIMI ($max_minutes dakika)"
    return 1
}

# -------------------------------------------------------------- bench modu

watch_bench() {
    local venv="${VLLM_VENV:-$HOME/venvs/vllm}"
    if [[ ! -x "$venv/bin/python" ]]; then
        echo "vLLM venv bulunamadi: $venv (VLLM_VENV ile gosterin)" >&2
        return 2
    fi
    cd "$ROOT" || return 2
    CKPT_REPO="${CKPT_REPO:-alztrk/bozkurt-50m-mid-v2}" \
    MAX_HOURS="${MAX_HOURS:-6}" \
    POLL_S="${POLL_S:-120}" \
    exec "$venv/bin/python" scripts/bench_vllm_v2/per_checkpoint.py
}

case "$MODE" in
    vm)    watch_vm ;;
    bench) watch_bench ;;
    *)
        echo "kullanim: watch_train.sh [vm|bench]" >&2
        exit 2
        ;;
esac
