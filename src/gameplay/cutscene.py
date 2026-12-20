"""Timed sequences written as generators: each `yield` waits for the next frame and returns dt.

The session runs one with `Session.play`; the player has no control until it ends.
"""

from __future__ import annotations

from collections.abc import Callable, Generator

from pyglm import glm

Cutscene = Generator[None, float, None]


def wait(seconds: float) -> Cutscene:
    while seconds > 0.0:
        seconds -= yield


def tween(seconds: float, apply: Callable[[float], None]) -> Cutscene:
    """Call `apply` every frame with the progress, ending exactly at 1."""
    elapsed = 0.0
    while elapsed < seconds:
        elapsed += yield
        apply(min(1.0, elapsed / seconds))


def glide(
    start: glm.vec3, end: glm.vec3, seconds: float, apply: Callable[[glm.vec3], None]
) -> Cutscene:
    return tween(seconds, lambda t: apply(glm.mix(start, end, t)))
