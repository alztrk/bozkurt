"""Midtraining kosusunu izler: surec bitene kadar her dakika durum yazar.

Kernel icinde tek dongu calisir (her seferinde yeni kernel acmaz); surec
bitince ya da zaman asiminda cikar. Cikti colab exec akisina basilir.
"""
import json
import os
import time

WORK = "/content/work"
STATE = f"{WORK}/state_mid.json"
METRICS = f"{WORK}/50m_mid.metrics.jsonl"
MAX_DK = 60

pid = int(json.load(open(STATE))["pid"])
print(f"izlenen pid: {pid}", flush=True)
for _ in range(MAX_DK):
    alive = os.path.exists(f"/proc/{pid}")
    line = "metrik yok"
    if os.path.exists(METRICS):
        recs = []
        for raw in open(METRICS, errors="replace"):
            try:
                recs.append(json.loads(raw))
            except Exception:
                pass
        tr = [r for r in recs if r.get("event") == "train"]
        if tr:
            last = tr[-1]
            line = (f"step {last['step']} | loss {last['loss']:.4f} | "
                    f"{last.get('tokens_per_second', 0):.0f} tok/s")
    print(f"{time.strftime('%H:%M:%S')} | {'canli' if alive else 'BITTI'} | {line}", flush=True)
    if not alive:
        break
    time.sleep(60)
