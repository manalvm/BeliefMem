import pytest

from smart_dice import BoardSpec


@pytest.fixture
def small_board() -> BoardSpec:
    """Hand-made N=20 board with known jumps.

    ladders: 3->11, 6->14      snakes: 17->4, 12->2
    """
    return BoardSpec(20, snakes={17: 4, 12: 2}, ladders={3: 11, 6: 14})


@pytest.fixture
def chain_board() -> BoardSpec:
    """Board whose ladder destination is another ladder's source (only legal with overlap allowed)."""
    return BoardSpec(20, snakes={18: 2}, ladders={3: 8, 8: 15}, allow_overlapping_endpoints=True)
