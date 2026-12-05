"""C4 (exploratory). Usage:
  python scripts/run_c4.py --mode full --stage pilot [--c3-data results/.../c3/data] [--workers 4]
  python scripts/run_c4.py --mode full --stage full  [--force]   (only after a passing pilot gate)"""
import argparse
import _common  # noqa: F401
from pathlib import Path

import yaml


def main():
    from boardmem.c3 import sha256
    from boardmem.c4 import run_full, run_pilot
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick", choices=["quick", "full"])
    ap.add_argument("--stage", default="pilot", choices=["pilot", "full"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--c3-data", default=None, help="C3 data shards: training labels are imported (and checked)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(_common.ROOT / "configs" / "c4.yaml"))[args.mode]
    cfg["backbone_path"] = str(_common.ROOT / cfg["backbone"])
    cfg["backbone_sha256"] = sha256(Path(cfg["backbone_path"]))
    cfg["device"] = "cpu"
    cfg["c3_data_dir"] = args.c3_data
    out = Path(args.out or _common.ROOT / "results" / f"c4_{args.mode}")
    if args.stage == "pilot":
        run_pilot(cfg, out, args.workers)
    else:
        for k, v in run_full(cfg, out, args.workers, force=args.force).items():
            print(k, v.shape)


if __name__ == "__main__":
    main()
