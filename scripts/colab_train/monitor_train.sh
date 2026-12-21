#!/usr/bin/env bash
# Egitim oturumunu canli tutan bekci (WSL).
# - 5 dk'da bir durum denetler (oturumu mesgul tutar, bos zaman asimini engeller)
# - egitim durmussa checkpoint'ten yeniden baslatir
# - oturum kaybolduysa yeni ADC/GPU oturumu acmayi dener
# - hedef adima ulasinca cikar
set -u

SESSION="${SESSION:-a100-web}"
POLL="${POLL:-300}"
MAX_HOURS="${MAX_HOURS:-12}"

BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=/home/agnes/.local/share/uv/tools/google-colab-cli/bin/python
TOKEN_FILE=/mnt/c/Users/agnes/.cache/huggingface/token
LOG="$BASE/monitor_train.log"

# ayni anda ikinci bir bekci egitim baslatmasin
exec 9>/tmp/bozkurt_monitor.lock
if ! flock -n 9; then
    echo "[monitor] zaten calisiyor, cikiliyor"
    exit 0
fi

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

adopt() { "$PY" "$BASE/adopt_web_session.py" "$SESSION" "$1" 2>/dev/null | tail -1; }

ensure_assignment() {
    if adopt "" | grep -q "kaydedildi"; then
        return 0
    fi
    local spec gpu extra out
    for spec in "A100|" "A100|--high-mem true" "G4|"; do
        gpu="${spec%%|*}"
        extra="${spec#*|}"
        out=$(colab new --session "$SESSION" --gpu "$gpu" $extra 2>&1)
        if echo "$out" | grep -q "READY"; then
            log "yeni oturum acildi: $gpu $extra"
            return 0
        fi
        log "$gpu $extra yok: $(echo "$out" | tail -1 | cut -c1-80)"
    done
    return 1
}

started=$(date +%s)
while [ $(( $(date +%s) - started )) -lt $(( MAX_HOURS * 3600 )) ]; do
    out=$(colab exec -s "$SESSION" --timeout 180 -f "$BASE/vm_status.py" 2>&1)
    if [ $? -ne 0 ]; then
        log "exec basarisiz; oturum araniyor"
        ensure_assignment || { sleep 120; continue; }
        continue
    fi
    json=$(echo "$out" | grep -E '^\{' | tail -1)
    echo "$json" >> "$LOG"
    if echo "$json" | grep -q '"done": true'; then
        log "EGITIM TAMAM"
        exit 0
    fi
    if echo "$json" | grep -q '"needs_relaunch": true'; then
        log "egitim durmus, yeniden baslatiliyor"
        colab exec -s "$SESSION" --timeout 2400 \
            --env "HF_TOKEN=$(cat "$TOKEN_FILE")" \
            -f "$BASE/relaunch.py" 2>&1 | tail -3 | tee -a "$LOG"
    fi
    sleep "$POLL"
done
log "MAX_HOURS doldu"
exit 1
