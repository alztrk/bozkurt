import subprocess

print(subprocess.run(
    ["python3", "/content/bozkurt/scripts/colab_train/vm_status.py"],
    capture_output=True, text=True).stdout[-700:])
print("--- train.log son ---")
print(open("/content/work/train.log", errors="replace").read()[-900:])
