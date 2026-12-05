"""BoardMem research package (depends on the frozen smart_dice course project, pinned 1.0.0)."""
from .env import check_smart_dice_version

check_smart_dice_version()
__version__ = "0.1.0"
