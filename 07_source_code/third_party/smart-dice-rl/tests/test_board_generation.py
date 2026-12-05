import pytest

from smart_dice import (REQUIRED_CONFIGS, BoardGenerationError, BoardSpec, BoardValidationError, GeneratorOptions,
                        generate_board, generate_layout_family)
from smart_dice.planning import bfs_shortest_path, value_iteration

SEEDS = range(8)


@pytest.mark.parametrize("n", sorted(REQUIRED_CONFIGS))
@pytest.mark.parametrize("seed", SEEDS)
def test_generated_boards_satisfy_rules(n, seed):
    s, l = REQUIRED_CONFIGS[n]
    b = generate_board(n, s, l, seed)
    assert b.board_size == n and b.n_snakes == s and b.n_ladders == l
    assert all(d > src for src, d in b.ladders.items())
    assert all(d < src for src, d in b.snakes.items())
    endpoints = [*b.snakes, *b.snakes.values(), *b.ladders, *b.ladders.values()]
    assert 1 not in endpoints and n not in endpoints
    assert len(endpoints) == len(set(endpoints))  # no duplicate sources and no overlapping endpoints
    assert not set(b.snakes) & set(b.ladders)
    assert bfs_shortest_path(b).reachable
    assert value_iteration(b, gamma=0.99).greedy_reaches_goal  # default goal-alignment constraint


@pytest.mark.parametrize("n", sorted(REQUIRED_CONFIGS))
def test_same_seed_reproduces_board(n):
    s, l = REQUIRED_CONFIGS[n]
    assert generate_board(n, s, l, 123).to_dict() == generate_board(n, s, l, 123).to_dict()


def test_different_seeds_give_different_layouts():
    a, b = generate_board(30, 3, 3, 1), generate_board(30, 3, 3, 2)
    assert not a.same_layout(b)


def test_json_round_trip(tmp_path):
    b = generate_board(50, 5, 5, 7)
    p = b.save_json(tmp_path / "b.json")
    b2 = BoardSpec.load_json(p)
    assert b2.to_dict() == b.to_dict() and b2.same_layout(b)
    d = b.to_dict()
    for key in ("board_id", "board_size", "snakes", "ladders", "generation_seed", "generation_version"):
        assert key in d


def test_layout_family_distinct_and_same_counts():
    fam = generate_layout_family(100, 8, 8, [10, 11, 12])
    assert [b.layout_version for b in fam] == [0, 1, 2]
    for b in fam:
        assert (b.board_size, b.n_snakes, b.n_ladders) == (100, 8, 8)
    assert not fam[0].same_layout(fam[1]) and not fam[1].same_layout(fam[2]) and not fam[0].same_layout(fam[2])


@pytest.mark.parametrize("bad", [
    dict(snakes={}, ladders={5: 3}),  # ladder going down
    dict(snakes={3: 5}, ladders={}),  # snake going up
    dict(snakes={}, ladders={1: 5}),  # starts at 1
    dict(snakes={20: 5}, ladders={}),  # starts at N
    dict(snakes={}, ladders={5: 20}),  # ends at N
    dict(snakes={8: 1}, ladders={}),  # ends at 1
    dict(snakes={9: 4}, ladders={4: 12}),  # overlapping endpoints
    dict(snakes={}, ladders={5: 25}),  # outside board
])
def test_invalid_boards_rejected(bad):
    with pytest.raises(BoardValidationError):
        BoardSpec(20, **bad)


def test_duplicate_source_rejected():
    with pytest.raises(BoardValidationError):
        BoardSpec(20, snakes={10: 4}, ladders={10: 15}, allow_overlapping_endpoints=True)


def test_impossible_configuration_fails_descriptively():
    with pytest.raises(BoardGenerationError):
        generate_board(10, 3, 3, 0)  # 12 endpoints > 8 interior squares
    with pytest.raises(BoardGenerationError, match="attempts"):
        generate_board(14, 3, 3, 0, options=GeneratorOptions(max_attempts=3, max_jump_retries=1))


def test_unreachable_goal_detected():
    # every square 14..19 is a snake source -> the goal can never be reached
    b = BoardSpec(20, snakes={14: 2, 15: 3, 16: 4, 17: 5, 18: 6, 19: 7}, ladders={})
    assert not bfs_shortest_path(b).reachable
