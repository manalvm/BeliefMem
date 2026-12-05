"""Train a frozen-to-be DPT backbone. Usage: python scripts/train_dpt.py --variant stationary --seed 0"""
import argparse
import _common  # noqa: F401
from pathlib import Path

from boardmem.dpt import DPTConfig, train_dpt

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="stationary", choices=["stationary", "nonstationary"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=20_000)
ap.add_argument("--boards", type=int, default=4000)
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--out", default=str(_common.ROOT / "results" / "dpt"))
args = ap.parse_args()
print(train_dpt(DPTConfig(n=args.n, variant=args.variant, seed=args.seed, steps=args.steps,
                          n_train_boards=args.boards), Path(args.out)))
