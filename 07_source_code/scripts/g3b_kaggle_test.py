"""G3-BANDIT on Kaggle, session 2 (G3_BANDIT.md): the pre-registered test and analysis, using the agents, beliefs and
frozen parameters committed in reference/g3_bandit/ (Amendment 1: frozen_params_a1.json; copied into results/ if not already present). Resumes."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="quick"); ap.add_argument("--workers", default="4")
a = ap.parse_args()
out = ROOT / "results" / ("g3_bandit" if a.mode == "full" else "g3_bandit_quick")
ref = ROOT / "reference" / "g3_bandit"
if a.mode == "full":
    need = list((ref / "agents").glob("*.pt")) + [ref / f"belief_H{H}.pt" for H in (100, 500, 32)] + [ref / "frozen_params.json", ref / "frozen_params_a1.json", ref / "gate.csv"]
    missing = [str(f) for f in need if not f.exists()]
    if missing or not list((ref / "agents").glob("*.pt")):
        sys.exit("notebook 18's outputs are not committed in reference/g3_bandit/ yet: " + ", ".join(missing))
    for f in need:
        dst = out / f.relative_to(ref)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst)
for cmd in (["g3_bandit.py", "--phase", "test", "--mode", a.mode, "--workers", a.workers], ["g3_bandit_analyse.py", "--mode", a.mode]):
    print("===", " ".join(cmd), flush=True)
    r = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / cmd[0])] + cmd[1:])
    if r.returncode:
        sys.exit(r.returncode)
