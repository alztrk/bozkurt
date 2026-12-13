"""Colab VM'inde test takimini kosar (zip yuklenmis olmali).

Kullanim (yerel terminalden):
    python -m zipfile -c bozkurt_test.zip src tests scripts
    colab new -s agent-test --gpu T4
    colab upload -s agent-test bozkurt_test.zip /content/bozkurt_test.zip
    colab exec -s agent-test -f scripts/colab_run_tests.py
    colab stop -s agent-test
"""

import sys
import unittest
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "tests").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))
    suite = unittest.TestLoader().discover(start_dir=str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print(f"GPU tests: ran={result.testsRun} failures={len(result.failures)} errors={len(result.errors)}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
