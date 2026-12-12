"""Level scripts by level id."""

from __future__ import annotations

from .base import LevelScript
from .level1 import Level1

LEVEL_SCRIPTS: dict[str, type[LevelScript]] = {"L1": Level1}
