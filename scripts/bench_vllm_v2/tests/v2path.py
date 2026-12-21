"""Testler icin ortak yol kurulumu.

Testler ``python -m unittest discover -s scripts/bench_vllm_v2/tests`` ile
calistirilir; bu durumda test dizini sys.path'e eklenir ve ``v2path`` import
edilebilir olur.
"""

import sys
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
ROOT = V2.parents[1]
VOCAB = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"

for path in (V2, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
