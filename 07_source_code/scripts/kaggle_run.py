"""Run one of the committed experiment scripts unchanged, optionally in QUICK mode.

QUICK mode only overrides module-level size constants (number of boards / training examples) and moves the seed
range to a reserved, never-analysed range (9,xxx,xxx), so quick numbers can never be confused with results and never
touch study boards. FULL mode calls the script's own main() with no change at all.

Usage: python scripts/kaggle_run.py <script> [--quick] [--workers N]
  <script> in {c_teacher_test, c_belief_stage0, c_belief_stage1, c_belief_stage2}
"""
import argparse
import importlib
import sys

import _common  # noqa: F401  (puts src/ on sys.path)

QUICK = {
    "c_teacher_test": {"OFFSET": 9_100_000, "N_BOARDS": 2},
    "c_belief_stage1": {"OFFSET": 9_200_000, "N_BOARDS": 2},
    "c_belief_stage2": {"OFFSET": 9_300_000, "N_BOARDS": 2, "DPT_SEEDS": (0,)},
    "c_belief_stage0": {"TRAIN_OFF": 9_400_000, "N_TRAIN_BOARDS": 200, "N_TRAIN": 1_000,
                        "VAL_OFF": 9_410_000, "N_VAL": 4, "N_TUNE": 2, "TEST_OFF": 9_420_000, "N_TEST": 2},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script", choices=sorted(QUICK))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    mod = importlib.import_module(a.script)
    if a.quick:
        for k, v in QUICK[a.script].items():
            assert hasattr(mod, k), f"{a.script} has no constant {k}"
            setattr(mod, k, v)
        print(f"[kaggle_run] QUICK mode for {a.script}: {QUICK[a.script]} (numbers are NOT results)", flush=True)
    else:
        print(f"[kaggle_run] FULL mode for {a.script}: committed script, unchanged", flush=True)
    sys.argv = [a.script + ".py", "--workers", str(a.workers)]
    mod.main()


if __name__ == "__main__":
    main()
