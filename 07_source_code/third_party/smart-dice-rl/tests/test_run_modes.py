import math

from smart_dice.experiments import load_configs
from smart_dice.run_modes import epsilon_decay_for_budget, make_run_config, write_config_dir


def test_full_mode_is_unchanged():
    base = load_configs()
    assert make_run_config(base, "full") == base


def test_quick_mode_only_shrinks_budgets():
    base = load_configs()
    q = make_run_config(base, "quick")
    # board definitions, rules, rewards and core hyperparameters untouched
    assert q["boards"]["static_boards"] == base["boards"]["static_boards"]
    assert q["boards"]["dynamic_layouts"] == base["boards"]["dynamic_layouts"]
    assert q["boards"]["generator"] == base["boards"]["generator"]
    assert q["experiments"]["rules"] == base["experiments"]["rules"]
    assert q["experiments"]["rewards"] == base["experiments"]["rewards"]
    assert q["experiments"]["evaluation"] == base["experiments"]["evaluation"]
    assert q["algorithms"]["defaults"] == base["algorithms"]["defaults"]
    assert q["experiments"]["static"]["episodes"][100] < base["experiments"]["static"]["episodes"][100]
    assert base["experiments"]["seeds"] == [0, 1, 2, 3, 4]  # base not mutated


def test_decay_formula_reproduces_full_config_values():
    base = load_configs()
    for mode, key in (("static", "episodes"), ("dynamic", "segment_episodes")):
        for n, e in base["experiments"][mode][key].items():
            assert epsilon_decay_for_budget(e, 1.0, 0.01) == base["algorithms"]["epsilon_decay"][mode][n]
    d = epsilon_decay_for_budget(300, 1.0, 0.01)
    assert math.isclose(d ** (0.7 * 300), 0.01, rel_tol=1e-3)


def test_written_config_round_trips(tmp_path):
    q = make_run_config(load_configs(), "quick")
    assert load_configs(write_config_dir(q, tmp_path)) == q
