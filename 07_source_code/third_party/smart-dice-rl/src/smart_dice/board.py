"""Board specification: an immutable snakes & ladders layout plus validation and JSON I/O.

Square numbering is 1..N. Square 1 is the start, square N is the (terminal) goal.
Snakes and ladders are stored separately but exposed through a combined ``jumps`` lookup.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

GENERATION_VERSION = "1.0"

# The three board configurations required by the professor (Section 6 of the assignment).
REQUIRED_CONFIGS: dict[int, tuple[int, int]] = {30: (3, 3), 50: (5, 5), 100: (8, 8)}


class BoardValidationError(ValueError):
    """Raised when a board layout violates the board rules."""


@dataclass(frozen=True)
class BoardSpec:
    """A single, fixed snakes & ladders layout.

    Attributes:
        board_size: N, the number of squares (goal square is N).
        snakes: mapping source -> destination with destination < source.
        ladders: mapping source -> destination with destination > source.
        board_id: human-readable unique id (includes a content hash).
        generation_seed: seed used by the generator (None for hand-made boards).
        generation_version: version of the generator algorithm.
        layout_version: index of this layout inside a dynamic schedule (0 for static boards).
        allow_overlapping_endpoints: if True, a jump destination may coincide with another
            jump's source/destination (only relevant for hand-made test boards).
    """

    board_size: int
    snakes: Mapping[int, int]
    ladders: Mapping[int, int]
    board_id: str = ""
    generation_seed: int | None = None
    generation_version: str = GENERATION_VERSION
    layout_version: int = 0
    allow_overlapping_endpoints: bool = False
    jumps: Mapping[int, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        snakes = {int(k): int(v) for k, v in dict(self.snakes).items()}
        ladders = {int(k): int(v) for k, v in dict(self.ladders).items()}
        object.__setattr__(self, "snakes", dict(sorted(snakes.items())))
        object.__setattr__(self, "ladders", dict(sorted(ladders.items())))
        self.validate()
        object.__setattr__(self, "jumps", {**self.snakes, **self.ladders})
        if not self.board_id:
            object.__setattr__(self, "board_id", self.default_board_id())

    # ------------------------------------------------------------------ properties
    @property
    def n_snakes(self) -> int:
        return len(self.snakes)

    @property
    def n_ladders(self) -> int:
        return len(self.ladders)

    @property
    def start(self) -> int:
        return 1

    @property
    def goal(self) -> int:
        return self.board_size

    def layout_hash(self) -> str:
        payload = json.dumps(
            {"N": self.board_size, "snakes": sorted(self.snakes.items()), "ladders": sorted(self.ladders.items())}
        )
        return hashlib.sha1(payload.encode()).hexdigest()[:8]

    def default_board_id(self) -> str:
        seed = "manual" if self.generation_seed is None else f"seed{self.generation_seed}"
        return f"N{self.board_size}_s{self.n_snakes}_l{self.n_ladders}_{seed}_{self.layout_hash()}"

    def same_layout(self, other: "BoardSpec") -> bool:
        return (
            self.board_size == other.board_size
            and dict(self.snakes) == dict(other.snakes)
            and dict(self.ladders) == dict(other.ladders)
        )

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        n = self.board_size
        if not isinstance(n, int) or n < 3:
            raise BoardValidationError(f"board_size must be an int >= 3, got {n!r}")
        problems: list[str] = []
        for src, dst in self.ladders.items():
            if not dst > src:
                problems.append(f"ladder {src}->{dst}: destination must be higher than source")
        for src, dst in self.snakes.items():
            if not dst < src:
                problems.append(f"snake {src}->{dst}: destination must be lower than source")
        dup = set(self.snakes) & set(self.ladders)
        if dup:
            problems.append(f"duplicate jump sources: {sorted(dup)}")
        for kind, mapping in (("snake", self.snakes), ("ladder", self.ladders)):
            for src, dst in mapping.items():
                for label, sq in (("source", src), ("destination", dst)):
                    if not 1 <= sq <= n:
                        problems.append(f"{kind} {src}->{dst}: {label} {sq} outside 1..{n}")
                    elif sq in (1, n):
                        problems.append(f"{kind} {src}->{dst}: {label} may not be square 1 or N={n}")
        if not self.allow_overlapping_endpoints:
            endpoints = [*self.snakes, *self.snakes.values(), *self.ladders, *self.ladders.values()]
            if len(endpoints) != len(set(endpoints)):
                seen, overlaps = set(), set()
                for e in endpoints:
                    (overlaps if e in seen else seen).add(e)
                problems.append(f"overlapping jump endpoints: {sorted(overlaps)}")
        if problems:
            raise BoardValidationError("; ".join(problems))

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        return {
            "board_id": self.board_id,
            "board_size": self.board_size,
            "snake_count": self.n_snakes,
            "ladder_count": self.n_ladders,
            "snakes": {str(k): v for k, v in self.snakes.items()},
            "ladders": {str(k): v for k, v in self.ladders.items()},
            "generation_seed": self.generation_seed,
            "generation_version": self.generation_version,
            "layout_version": self.layout_version,
            "allow_overlapping_endpoints": self.allow_overlapping_endpoints,
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "BoardSpec":
        return cls(
            board_size=int(d["board_size"]),
            snakes={int(k): int(v) for k, v in d["snakes"].items()},
            ladders={int(k): int(v) for k, v in d["ladders"].items()},
            board_id=d.get("board_id", ""),
            generation_seed=d.get("generation_seed"),
            generation_version=d.get("generation_version", GENERATION_VERSION),
            layout_version=int(d.get("layout_version", 0)),
            allow_overlapping_endpoints=bool(d.get("allow_overlapping_endpoints", False)),
        )

    def save_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load_json(cls, path: str | Path) -> "BoardSpec":
        return cls.from_dict(json.loads(Path(path).read_text()))
