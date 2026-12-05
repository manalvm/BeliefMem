"""G3-BANDIT on Kaggle, session 1 (G3_BANDIT.md): train the agents (GPU if present), ICL gate, learned beliefs,
validation-select. Every phase resumes. Afterwards the frozen parameters, agents and beliefs are committed to
reference/g3_bandit/ BEFORE the test session (scripts/g3b_kaggle_test.py)."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="quick"); ap.add_argument("--workers", default="4")
a = ap.parse_args()
for ph in ("agents", "gate", "belief", "tune"):
    print(f"=== phase {ph}", flush=True)
    r = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / "g3_bandit.py"), "--phase", ph, "--mode", a.mode, "--workers", a.workers])
    if r.returncode:
        sys.exit(r.returncode)
