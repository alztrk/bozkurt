#!/usr/bin/env bash
# Colab'da GPU acilinca egitimi otomatik baslatan yerel orkestrator (WSL).
#
# Akis:
#   1. Oturum yoksa A100 -> G4 dener; PREMIUM_WAIT_MIN dolunca T4'e duser.
#   2. Paketi yukler, vm_setup.py calistirir (veri indirme + egitim + ckpt senkronu).
#   3. 5 dk'da bir vm_status.py ile durumu denetler; oturum duserse yeniden kurar
#      (checkpoint HF'den geri gelir, egitim kaldigi yerden surer).
#   4. Hedef adima ulasinca cikar.
#
# Kullanim: bash auto_train.sh
set -u

SESSION="${SESSION:-bozkurt-train}"
PREMIUM_WAIT_MIN="${PREMIUM_WAIT_MIN:-45}"
MAX_HOURS="${MAX_HOURS:-20}"
ALLOW_T4="${ALLOW_T4:-0}"   # 1: premium yoksa T4'e dus; 0: yalniz A100/G4 bekle
POLL_SEC="${POLL_SEC:-300}"

BASE="${BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BUNDLE="${BUNDLE:-/mnt/c/Users/agnes/AppData/Local/Temp/opencode/colab_train_bundle.zip}"
TOKEN_FILE=/mnt/c/Users/agnes/.cache/huggingface/token
LOG="$BASE/auto_train.log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

ensure_session() {
    if colab sessions 2>/dev/null | grep -q "$SESSION"; then
        log "oturum hazir: $SESSION"
        return 0
    fi
    local deadline=$(( $(date +%s) + PREMIUM_WAIT_MIN * 60 ))
    while true; do
        local gpu out extra label
        for gpu in A100 H100 G4 L4; do
            for extra in "" "--high-mem true"; do
                if [ "$gpu" != "A100" ] && [ -n "$extra" ]; then continue; fi
                label="$gpu${extra:+ (high-mem)}"
                out=$(colab new --session "$SESSION" --gpu "$gpu" $extra 2>&1)
                if echo "$out" | grep -q "READY"; then
                    log "$label oturumu hazir"
                    return 0
                fi
                log "$label yok: $(echo "$out" | tail -1 | cut -c1-90)"
            done
        done
        if [ "$ALLOW_T4" != "1" ] && [ "$(date +%s)" -ge "$deadline" ]; then
            log "premium kapasite yok; T4 fallback kapali (ALLOW_T4=0), beklemeye devam"
            deadline=$(( $(date +%s) + PREMIUM_WAIT_MIN * 60 ))
        elif [ "$ALLOW_T4" = "1" ] && [ "$(date +%s)" -ge "$deadline" ]; then
            break
        fi
        sleep 90
    done
    log "premium kapasite yok, T4 fallback"
    while true; do
        local out
        out=$(colab new --session "$SESSION" --gpu T4 2>&1)
        if echo "$out" | grep -q "READY"; then
            log "T4 oturumu hazir"
            return 0
        fi
        log "T4 yok: $(echo "$out" | tail -1 | cut -c1-90)"
        sleep 60
    done
}

started=$(date +%s)
limit=$(( MAX_HOURS * 3600 ))
while [ $(( $(date +%s) - started )) -lt "$limit" ]; do
    ensure_session || continue

    log "paket yukleniyor"
    colab upload -s "$SESSION" "$BUNDLE" /content/colab_train_bundle.zip 2>&1 | tail -1 | tee -a "$LOG"

    log "kurulum/egitim baslatiliyor"
    colab exec -s "$SESSION" --timeout 2400 \
        --env "HF_TOKEN=$(cat "$TOKEN_FILE")" \
        -f "$BASE/vm_setup.py" 2>&1 | tee -a "$LOG" | tail -15

    while true; do
        sleep "$POLL_SEC"
        out=$(colab exec -s "$SESSION" --timeout 180 -f "$BASE/vm_status.py" 2>&1)
        if [ $? -ne 0 ]; then
            log "oturum dustu: $(echo "$out" | tail -1 | cut -c1-90)"
            break
        fi
        echo "$out" | grep -E '^\{' | tail -1 | tee -a "$LOG"
        if echo "$out" | grep -q '"done": true'; then
            log "EGITIM TAMAM"
            exit 0
        fi
        if echo "$out" | grep -q '"needs_relaunch": true'; then
            log "egitim durmus, yeniden baslatilacak"
            break
        fi
    done
done
log "MAX_HOURS doldu, cikiliyor"
exit 1
