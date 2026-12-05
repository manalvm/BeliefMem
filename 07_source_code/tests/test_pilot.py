import yaml
from pathlib import Path

from boardmem.pilot import run_pilot


def test_pilot_is_reproducible_across_processes(tmp_path):
    cfg = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "pilot.yaml"))["quick"]
    cfg = {**cfg, "n_val_boards": 1, "n_test_boards": 1}
    r1, i1 = run_pilot(cfg, tmp_path / "a", workers=2)
    r2, i2 = run_pilot(cfg, tmp_path / "b", workers=1)
    cols = [c for c in r1.columns if c != "seconds"]
    assert r1[cols].equals(r2[cols]) and i1.equals(i2)
    # oracle is an upper bound of every heuristic and of random selection
    for h in ("J_fifo", "J_dedup_latest", "J_jump_priority", "J_removal_effect", "J_random"):
        assert (r1["J_oracle_used"] >= r1[h] - 1e-9).all()


def test_pilot_resumes_from_shards(tmp_path):
    cfg = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "pilot.yaml"))["quick"]
    cfg = {**cfg, "n_val_boards": 1, "n_test_boards": 1}
    r1, _ = run_pilot(cfg, tmp_path, workers=1)
    shards = sorted((tmp_path / "shards").glob("*.pkl"))
    shards[0].unlink()  # simulate a disconnect before the last job was saved
    r2, _ = run_pilot(cfg, tmp_path, workers=1)
    cols = [c for c in r1.columns if c != "seconds"]
    assert r1[cols].equals(r2[cols])
