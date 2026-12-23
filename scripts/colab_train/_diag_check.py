import glob
import json
import os

work = "/content/work"


def read_pid(path):
    try:
        pid = json.load(open(path)).get("pid") if path.endswith(".json") else int(open(path).read().strip())
        return pid, os.path.exists(f"/proc/{pid}")
    except Exception as exc:  # noqa: BLE001
        return None, f"hata: {exc}"


print("egitim (state.json):", read_pid(f"{work}/state.json"))
print("senkron (sync.pid):", read_pid(f"{work}/sync.pid"))
mirror = sorted(glob.glob(f"{work}/mirror/*.pt"))
print("mirror dosyalari:", len(mirror), [os.path.basename(p) for p in mirror[-3:]])
log = "/content/work/train.log"
print("--- train.log son 5 ---")
print("\n".join(open(log, errors="replace").read().splitlines()[-5:]))
print("--- sync.log son 5 ---")
try:
    print("\n".join(open(f"{work}/sync.log", errors="replace").read().splitlines()[-5:]))
except FileNotFoundError:
    print("sync.log yok")
