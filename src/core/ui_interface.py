"""2D UI drawing protocol in virtual 1920x1080 coordinates."""

from __future__ import annotations

from typing import Literal, Protocol

VIRTUAL_WIDTH = 1920
VIRTUAL_HEIGHT = 1080

TextAlign = Literal["left", "center", "right"]
FontRole = Literal["body", "italic", "title"]


class UI2DRenderer(Protocol):
    def draw_sprite(
        self,
        texture_path: str,
        x: float,
        y: float,
        w: float,
        h: float,
        tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None: ...

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        color: tuple[float, float, float, float],
    ) -> None: ...

    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        size: int,
        font: FontRole = "body",
        color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        align: TextAlign = "left",
        max_width: float | None = None,
    ) -> None: ...
