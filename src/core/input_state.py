"""Raw input state and window control protocol (no GLFW imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class InputState:
    keys_down: set[int] = field(default_factory=set)
    keys_pressed: set[int] = field(default_factory=set)  # true on press frame only
    mouse_down: set[int] = field(default_factory=set)
    mouse_pressed: set[int] = field(default_factory=set)
    mouse_released: set[int] = field(default_factory=set)
    mouse_x: float = 0.0  # virtual 1920x1080 space
    mouse_y: float = 0.0
    mouse_dx: float = 0.0  # raw cursor delta for camera
    mouse_dy: float = 0.0
    scroll_y: float = 0.0


class WindowControl(Protocol):
    def set_cursor_locked(self, locked: bool) -> None: ...
    def request_close(self) -> None: ...
    def toggle_fullscreen(self) -> None: ...
