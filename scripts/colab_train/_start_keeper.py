import subprocess

pull = subprocess.run(["git", "-C", "/content/bozkurt", "pull", "--ff-only"],
                      capture_output=True, text=True)
print((pull.stdout or pull.stderr)[-300:])
cmd = ("setsid python3 /content/bozkurt/scripts/colab_train/keeper_150m.py "
       "> /content/work/keeper.log 2>&1 < /dev/null & echo $! > /content/work/keeper.pid; "
       "sleep 3; echo keeper_pid=$(cat /content/work/keeper.pid); "
       "echo '--- keeper.log ---'; head -3 /content/work/keeper.log")
print(subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout)
