import json
import os
import subprocess

print(subprocess.run(
    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv"],
    capture_output=True, text=True).stdout)
try:
    state = json.load(open("/content/work/state.json"))
    pid = int(state["pid"])
    print("state.json pid:", pid, "canli:", os.path.exists(f"/proc/{pid}"))
except Exception as exc:  # noqa: BLE001
    print("state okunamadi:", exc)
try:
    keeper = int(open("/content/work/keeper.pid").read().strip())
    print("keeper:", keeper)
except Exception:  # noqa: BLE001
    print("keeper.pid yok")
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace")
    except OSError:
        continue
    if "bozkurt.train" in cmd or "keeper_150m" in cmd:
        print("surec:", pid, cmd.replace("\x00", " ")[:110])
