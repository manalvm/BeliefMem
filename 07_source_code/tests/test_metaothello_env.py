import numpy as np

from boardmem import metaothello_env as E
from boardmem import metaothello_room as M


def test_rules_on_a_line_of_three():
    b = np.zeros((8, 8), np.int8)
    b[0, 1:4] = E.WHITE; b[0, 4] = E.BLACK                   # black plays a1 (square 0): W W W flanked by B
    assert E.is_valid(b, E.BLACK, 0, 0, "classic") and E.is_valid(b, E.BLACK, 0, 0, "nomidflip")
    assert list(E.apply(b, E.BLACK, 0, "classic")[0, :5]) == [-1, -1, -1, -1, -1]
    assert list(E.apply(b, E.BLACK, 0, "nomidflip")[0, :5]) == [-1, -1, 1, -1, -1]
    assert list(E.apply(b, E.BLACK, 0, "delflank")[0, :5]) == [-1, 0, 0, 0, -1]
    assert not E.is_valid(b, E.BLACK, 0, 0, "delflank")       # no adjacent own piece


def test_starts_and_own_rule_consistency():
    assert E.init_board("classic")[3, 3] == E.WHITE and E.init_board("delflank")[2, 2] == E.BLACK
    rng = np.random.default_rng(0)
    for v in E.VARIANTS:
        for (b, c, m, a, s) in E.random_game(v, rng):
            assert E.consistent(b, c, m, a)[E.VARIANTS.index(v)]


def test_beliefs():
    C = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 1, 0]], bool)
    assert M.point_belief(C) == 1 and M.point_elim(C) == 1
    assert M.point_belief(C[[1, 3]]) is None and M.point_elim(C[[1, 3]]) is None
