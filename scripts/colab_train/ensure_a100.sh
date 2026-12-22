#!/usr/bin/env bash
# A100 oturumu acar (kapasite varsa); yoksa G4'u dener. Sonucu net yazar.
set -u
SESSION="${SESSION:-a100-web}"
TRIES="${TRIES:-8}"
for i in $(seq 1 "$TRIES"); do
    out=$(colab new -s "$SESSION" --gpu A100 2>&1)
    last=$(echo "$out" | tail -1 | cut -c1-110)
    echo "[A100 deneme $i] $last"
    if echo "$out" | grep -qi "ready\|created\|hazir"; then
        echo "SONUC: A100_READY"
        exit 0
    fi
    sleep 60
done
for i in 1 2 3; do
    out=$(colab new -s "$SESSION" --gpu G4 2>&1)
    last=$(echo "$out" | tail -1 | cut -c1-110)
    echo "[G4 deneme $i] $last"
    if echo "$out" | grep -qi "ready\|created\|hazir"; then
        echo "SONUC: G4_READY"
        exit 0
    fi
    sleep 60
done
echo "SONUC: YOK"
exit 1
