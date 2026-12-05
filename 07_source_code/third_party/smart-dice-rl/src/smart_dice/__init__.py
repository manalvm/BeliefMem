"""Smart Dice Board Game - tabular reinforcement learning (static board + Dynamic Board Challenge 3)."""

from .board import REQUIRED_CONFIGS, BoardSpec, BoardValidationError
from .board_generator import BoardGenerationError, GeneratorOptions, generate_board, generate_layout_family
from .environment import (EpisodeBoundarySchedule, EpisodeEndedError, SmartDiceEnv, StaticSchedule,
                          StepBoundarySchedule)
from .rewards import EventType, RewardConfig
from .rules import ACTIONS, GameRules, transition

__version__ = "1.0.0"
