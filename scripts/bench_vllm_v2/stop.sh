#!/usr/bin/env bash
# Yalnizca serve.sh'in baslattigi vLLM sunucusunu, kaydedilen tam PID ile durdurur.
# Agac halinde oldurme YOK (taskkill /T, pkill -f vb. kullanilmaz).
set -euo pipefail

PIDFILE="/tmp/vllm_bozkurt_v2.pid"

if [ ! -f "$PIDFILE" ]; then
    echo "PID dosyasi yok: $PIDFILE (servis serve.sh ile baslatilmamis)." >&2
    exit 1
fi
PID="$(cat "$PIDFILE")"
if ! kill -0 "$PID" 2>/dev/null; then
    echo "PID $PID calismiyor; dosya temizleniyor."
    rm -f "$PIDFILE"
    exit 0
fi

echo "SIGTERM -> PID $PID"
kill "$PID"
for _ in $(seq 1 60); do
    if ! kill -0 "$PID" 2>/dev/null; then
        break
    fi
    sleep 1
done
if kill -0 "$PID" 2>/dev/null; then
    echo "PID $PID 60 sn icinde kapanmadi; SIGKILL (yalnizca bu PID)." >&2
    kill -9 "$PID"
fi
rm -f "$PIDFILE"
echo "Durduruldu."
