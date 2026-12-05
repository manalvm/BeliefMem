"""C3 experiment. Usage: python scripts/run_c3.py --mode full --workers 4 [--device cpu|cuda] [--out DIR]
[--c1-shards results/.../pilot_dpt/shards]  (optional cross-check against the C1 DPT pilot)"""
import argparse
import _common  # noqa: F401
from pathlib import Path

import yaml


def main():
    from boardmem.c3 import crosscheck_c1, run_c3, sha256
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick", choices=["quick", "full"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--c1-shards", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(_common.ROOT / "configs" / "c3.yaml"))[args.mode]
    cfg["backbone_path"] = str(_common.ROOT / cfg["backbone"])
    cfg["backbone_ns_path"] = str(_common.ROOT / cfg["backbone_ns"])
    cfg["backbone_sha256"] = sha256(Path(cfg["backbone_path"]))
    cfg["device"] = args.device
    out = Path(args.out or _common.ROOT / "results" / f"c3_{args.mode}")
    tables = run_c3(cfg, out, workers=args.workers)
    for k, v in tables.items():
        print(k, v.shape)
    if args.c1_shards:
        cc = crosscheck_c1(cfg, out, Path(args.c1_shards))
        cc.to_csv(out / "c3_crosscheck_c1.csv", index=False)
        print("cross-check vs C1:", len(cc), "values, max |diff| =", cc.absdiff.max() if len(cc) else "n/a")


if __name__ == "__main__":
    main()
