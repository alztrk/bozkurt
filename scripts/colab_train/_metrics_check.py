import json, os

path = "/content/work/150m_pretrain.metrics.jsonl"
if not os.path.exists(path):
    print("metrik dosyasi yok:", path)
    import glob
    print("work icerigi:", sorted(os.listdir("/content/work"))[:20])
else:
    recs = []
    for line in open(path, errors="replace"):
        try:
            recs.append(json.loads(line))
        except Exception:
            pass
    tr = [r for r in recs if r.get("event") == "train"]
    if tr:
        r = tr[-1]
        sp = [x.get("tokens_per_second", 0) for x in tr if x.get("tokens_per_second")][3:]
        print("adim:", r["step"], "| token:", r.get("tokens_processed"),
              "| loss %.4f" % r["loss"],
              "| ort %.0f tok/s" % (sum(sp) / len(sp) if sp else 0))
    print("digier olaylar:", sorted({r.get("event") for r in recs}))
    for r in recs:
        if r.get("event") != "train":
            print({k: r[k] for k in list(r)[:6]})
