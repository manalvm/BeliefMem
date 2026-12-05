from smart_dice import BoardSpec, GameRules, RewardConfig, generate_layout_family, transition
from smart_dice.planning import bfs_distances_to_goal, bfs_shortest_path, value_iteration


def replay(board, actions):
    s, states = 1, [1]
    for a in actions:
        t = transition(board, GameRules(), RewardConfig(), s, a)
        s = t.next_state
        states.append(s)
    return states


def test_bfs_finds_valid_shortest_path(small_board):
    r = bfs_shortest_path(small_board)
    assert r.reachable and r.path[0] == 1 and r.path[-1] == 20
    # known optimum: 1 -5-> 6 (ladder -> 14) -6-> 20  = 2 moves
    assert r.min_moves == 2
    assert list(r.path) == replay(small_board, r.actions)


def test_bfs_on_empty_board():
    r = bfs_shortest_path(BoardSpec(30, snakes={}, ladders={}))
    assert r.min_moves == 5  # ceil(29 / 6)
    assert list(r.path) == replay(BoardSpec(30, snakes={}, ladders={}), r.actions)


def test_bfs_updates_when_layout_changes():
    fam = generate_layout_family(50, 5, 5, [3, 4])
    r0, r1 = bfs_shortest_path(fam[0]), bfs_shortest_path(fam[1])
    for b, r in ((fam[0], r0), (fam[1], r1)):
        assert list(r.path) == replay(b, r.actions) and r.path[-1] == 50
    assert r0.path != r1.path


def test_bfs_distance_table_consistent(small_board):
    d = bfs_distances_to_goal(small_board)
    assert d[20] == 0 and d[1] == bfs_shortest_path(small_board).min_moves


def test_value_iteration_matches_bellman(small_board):
    vi = value_iteration(small_board, gamma=0.9)
    rules, R = GameRules(), RewardConfig()
    for s in range(1, 20):
        for a in range(1, 7):
            t = transition(small_board, rules, R, s, a)
            target = t.reward + (0.0 if t.terminated else 0.9 * vi.v[t.next_state - 1])
            assert abs(vi.q[s - 1, a - 1] - target) < 1e-8
    assert vi.greedy_reaches_goal and vi.greedy_rollout_states[-1] == 20
