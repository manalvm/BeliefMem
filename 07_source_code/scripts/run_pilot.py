"""E0 / C1 oracle-gap experiment. Usage: python scripts/run_pilot.py --mode full [--agent dpt --ckpt X.pt]"""
import argparse
import _common  # noqa: F401
from pathlib import Path

import yaml

from boardmem.pilot import run_pilot
from boardmem.summarize import write_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick", choices=["quick", "full", "dpt"])
    ap.add_argument("--agent", default="bayes", choices=["bayes", "dpt"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(_common.ROOT / "configs" / "pilot.yaml"))[args.mode]
    cfg.update({"agent": args.agent, "dpt_ckpt": args.ckpt, "device": args.device})
    out = Path(args.out or _common.ROOT / "results" / f"pilot_{args.mode}_{args.agent}")
    run_pilot(cfg, out, workers=1 if args.agent == "dpt" else args.workers)
    gate = yaml.safe_load(open(_common.ROOT / "configs" / "pilot.yaml"))["gate"]
    for name, df in write_all(out, gate["rho_threshold"]).items():
        print(name, df.shape)


if __name__ == "__main__":  # required: pilot workers use the 'spawn' start method
    main()
