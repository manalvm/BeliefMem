"""MetaOthello rule variants (Chawla, Hall, Lovato, ICML 2026), re-implemented from the published rules.

Variants used by G3-MO (Iago is excluded: it only permutes move tokens, the board dynamics are Classic):
  * classic   : start W d4,e5 / B e4,d5; a move must be on an empty square and flank >= 1 opponent piece;
                every flanked opponent piece is flipped.
  * nomidflip : Classic start and validity; in each flanked line only the first and last piece are flipped
                (a line of one piece is flipped).
  * delflank  : open-spread start (W c6,f3 / B c3,f6, i.e. board[2,5], board[5,2] = W; board[2,2], board[5,5] = B);
                a move must be on an empty square adjacent (8-neighbourhood) to an own piece; flanked opponent pieces
                are deleted.
Game generation as in the official engine: black (-1) moves first, uniform random valid move, pass when no valid move,
the game ends after two consecutive passes or 60 steps (passes count as steps).
The official engine (MIT) can be cross-checked move by move with `crosscheck_official` when it is installed.
"""
from __future__ import annotations

import numpy as np

BLACK, WHITE, EMPTY = -1, 1, 0
N = 8
MAX_STEPS = 60
VARIANTS = ("classic", "nomidflip", "delflank")
DIRS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]


def init_board(v: str) -> np.ndarray:
    b = np.zeros((N, N), np.int8)
    if v == "delflank":
        b[2, 5] = WHITE; b[5, 2] = WHITE; b[2, 2] = BLACK; b[5, 5] = BLACK
    else:
        b[3, 3] = WHITE; b[4, 4] = WHITE; b[3, 4] = BLACK; b[4, 3] = BLACK
    return b


def _lines(b: np.ndarray, x: int, y: int, c: int):
    """For each direction: the list of contiguous opponent squares that are closed by an own piece (flanked line)."""
    out = []
    for dx, dy in DIRS:
        nx, ny = x + dx, y + dy
        run = []
        while 0 <= nx < N and 0 <= ny < N and b[nx, ny] == -c:
            run.append((nx, ny)); nx += dx; ny += dy
        if run and 0 <= nx < N and 0 <= ny < N and b[nx, ny] == c:
            out.append(run)
    return out


def is_valid(b: np.ndarray, c: int, x: int, y: int, v: str) -> bool:
    if b[x, y] != EMPTY:
        return False
    if v == "delflank":
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < N and 0 <= ny < N and b[nx, ny] == c:
                return True
        return False
    return len(_lines(b, x, y, c)) > 0


def valid_moves(b: np.ndarray, c: int, v: str) -> list[int]:
    return [x * N + y for x in range(N) for y in range(N) if is_valid(b, c, x, y, v)]


def apply(b: np.ndarray, c: int, m: int, v: str) -> np.ndarray:
    """Board after colour c plays square m under variant v (validity is NOT checked here)."""
    x, y = divmod(m, N)
    lines = _lines(b, x, y, c)
    a = b.copy()
    a[x, y] = c
    for run in lines:
        if v == "classic":
            for sq in run:
                a[sq] = c
        elif v == "nomidflip":
            for sq in {run[0], run[-1]}:
                a[sq] = c
        else:
            for sq in run:
                a[sq] = EMPTY
    return a


def random_game(v: str, rng: np.random.Generator) -> list[tuple]:
    """One random game; returns its non-pass transitions (board_before, colour, move, board_after, step)."""
    b, c = init_board(v), BLACK
    out, passes = [], 0
    for step in range(MAX_STEPS):
        mv = valid_moves(b, c, v)
        if not mv:
            passes += 1
            c = -c
            if passes >= 2:
                break
            continue
        passes = 0
        m = int(rng.choice(mv))
        a = apply(b, c, m, v)
        out.append((b, c, m, a, step))
        b, c = a, -c
    return out


def consistent(b: np.ndarray, c: int, m: int, a: np.ndarray) -> np.ndarray:
    """Boolean (3,): which variants could have produced this transition (valid move AND identical next board)."""
    x, y = divmod(m, N)
    return np.array([is_valid(b, c, x, y, v) and np.array_equal(apply(b, c, m, v), a) for v in VARIANTS])


def disc_diff(b: np.ndarray, c: int) -> int:
    return int((b == c).sum() - (b == -c).sum())


def greedy_move(b: np.ndarray, c: int, v: str) -> int | None:
    """Move maximising the mover's disc difference after the move under variant v (ties -> lowest square)."""
    best, arg = None, None
    for m in valid_moves(b, c, v):
        d = disc_diff(apply(b, c, m, v), c)
        if best is None or d > best:
            best, arg = d, m
    return arg


def crosscheck_official(n_games: int = 200, seed: int = 0) -> dict:
    """Move-by-move comparison with the official `metaothello` package (if installed): for random positions reached
    by our engine, compare the set of valid moves and the next board for every valid move. Returns mismatch counts."""
    from metaothello.games import GAME_REGISTRY                       # official engine (MIT), optional
    letters, numbers = "abcdefgh", "12345678"
    name = lambda m: letters[m % N] + numbers[m // N]
    rng = np.random.default_rng(seed)
    res = {}
    for v in VARIANTS:
        bad_valid = bad_next = checked = 0
        for _ in range(n_games):
            for (b, c, m, a, step) in random_game(v, rng):
                g = GAME_REGISTRY[v](); g.board = b.astype(float).copy(); g.next_color = c; g.valid_moves = None
                off = sorted(x * N + y for x in range(N) for y in range(N)
                             if g.is_valid_move(name(x * N + y)))
                if off != valid_moves(b, c, v):
                    bad_valid += 1
                for mm in valid_moves(b, c, v):
                    g2 = GAME_REGISTRY[v](); g2.board = b.astype(float).copy(); g2.next_color = c; g2.valid_moves = None
                    g2.play_move(name(mm))
                    if not np.array_equal(g2.board.astype(np.int8), apply(b, c, mm, v)):
                        bad_next += 1
                checked += 1
        res[v] = {"positions": checked, "valid_set_mismatch": bad_valid, "next_board_mismatch": bad_next}
    return res
