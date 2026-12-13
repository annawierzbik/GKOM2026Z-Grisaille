"""Level scripts by level id."""

from __future__ import annotations

from .base import LevelScript
from .finale import Finale
from .level1 import Level1
from .level2 import Level2
from .level3 import Level3

LEVEL_SCRIPTS: dict[str, type[LevelScript]] = {
    "L1": Level1,
    "L2": Level2,
    "L3": Level3,
    "F": Finale,
}
