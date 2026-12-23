"""tokenized_v7'yi dil basina tek shard'a birlestirip HF cache reposuna yukler.

Kuyrukta bekleyen bir exec tarafindan calistirilir; isi ayrik bir surece
(setsid) devreder ve hemen doner. Disk alani yetmezse birlestirme atlanir.
"""
import subprocess
from pathlib import Path

ROOT = "/content/bozkurt"
SRC = "/content/data/tokenized_v7"
OUT = "/content/work/merged_v7"
CACHE_REPO = "alztrk/bozkurt-v7-merged-cache"
JOB = Path("/content/work/merge_job.py")
LOG = "/content/work/merge_upload.log"

job_code = f'''
import os, shutil, subprocess, sys
free = shutil.disk_usage("/content").free
if free < 36_000_000_000:
    print("disk yetersiz, birlestirme atlandi:", free, flush=True)
    raise SystemExit(0)
r = subprocess.run([sys.executable, "{ROOT}/scripts/merge_tokenized_shards.py",
                    "--source", "{SRC}", "--out", "{OUT}"],
                   capture_output=True, text=True)
print(r.stdout[-800:]); print(r.stderr[-800:], flush=True)
if r.returncode != 0:
    raise SystemExit(r.returncode)
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("{CACHE_REPO}", repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path="{OUT}/tokenized_v7", path_in_repo="tokenized_v7",
                  repo_id="{CACHE_REPO}", repo_type="dataset",
                  commit_message="birlesik tokenized_v7")
api.upload_folder(folder_path="/content/data/tokenizer", path_in_repo="tokenizer",
                  repo_id="{CACHE_REPO}", repo_type="dataset",
                  commit_message="tokenizer")
shutil.rmtree("{OUT}", ignore_errors=True)
print("cache hazir: {CACHE_REPO}", flush=True)
'''

JOB.write_text(job_code)
with open(LOG, "wb") as log:
    proc = subprocess.Popen(
        ["setsid", "/usr/bin/python3", str(JOB)],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True)
print("merge_pid:", proc.pid)
