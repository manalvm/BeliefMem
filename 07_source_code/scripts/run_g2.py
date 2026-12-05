"""Gate G2 ICL checks for a DPT checkpoint. Usage: python scripts/run_g2.py --ckpt X.pt --boards 100"""
import argparse
import _common  # noqa: F401
from pathlib import Path

from boardmem.dpt import DPTAgent
from boardmem.dpt_eval import g2_summary, icl_checks

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--boards", type=int, default=100)
ap.add_argument("--out", default=str(_common.ROOT / "results" / "g2"))
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
df = icl_checks(DPTAgent(args.ckpt), 30, n_boards=args.boards)
tag = Path(args.ckpt).stem
df.to_csv(out / f"icl_{tag}.csv", index=False)
s = g2_summary(df); s.to_csv(out / f"g2_{tag}.csv", index=False)
print(s.T.to_string())
