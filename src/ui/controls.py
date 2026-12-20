"""All key and mouse bindings in one place (GLFW key codes, without importing GLFW)."""

from __future__ import annotations

from enum import Enum, auto

from src.core.input_state import InputState
from src.gameplay.palette import PERMANENT_ORDER, SLOT_COUNT
from src.gameplay.session import PlayerCommand


class Action(Enum):
    FORWARD = auto()
    BACK = auto()
    LEFT = auto()
    RIGHT = auto()
    RUN = auto()
    TAKE = auto()
    PAINT = auto()
    POUR = auto()
    LET_GO = auto()
    INTERACT = auto()
    FREE_CURSOR = auto()
    PAUSE = auto()
    FULLSCREEN = auto()
    DEBUG = auto()


# Keyboard bindings: GLFW key code and the label shown in prompts.
_KEYS: dict[Action, tuple[int, str]] = {
    Action.FORWARD: (87, "W"),
    Action.BACK: (83, "S"),
    Action.LEFT: (65, "A"),
    Action.RIGHT: (68, "D"),
    Action.RUN: (340, "Shift"),
    Action.POUR: (81, "Q"),
    Action.LET_GO: (88, "X"),
    Action.INTERACT: (69, "E"),
    Action.FREE_CURSOR: (258, "Tab"),
    Action.PAUSE: (256, "Esc"),
    Action.FULLSCREEN: (300, "F11"),
    Action.DEBUG: (290, "F1"),
}
_MOUSE: dict[Action, tuple[int, str]] = {
    Action.TAKE: (0, "LMB"),
    Action.PAINT: (1, "RMB"),
}
_KEY_1 = 49  # keys 1-3 select slots, 4-6 select permanent colours


def label(action: Action) -> str:
    """Text for the `[KEY]` placeholders in docs/ingame_text.md."""
    return (_KEYS.get(action) or _MOUSE[action])[1]


def held(inp: InputState, action: Action) -> bool:
    if action in _KEYS:
        return _KEYS[action][0] in inp.keys_down
    return _MOUSE[action][0] in inp.mouse_down


def pressed(inp: InputState, action: Action) -> bool:
    if action in _KEYS:
        return _KEYS[action][0] in inp.keys_pressed
    return _MOUSE[action][0] in inp.mouse_pressed


def advanced(inp: InputState) -> bool:
    """A click, Space or Enter: go on to the next page or slide."""
    return 0 in inp.mouse_pressed or not inp.keys_pressed.isdisjoint((32, 257))


def player_command(inp: InputState) -> PlayerCommand:
    """Translate raw input. While the cursor is free the mouse belongs to the HUD."""
    cursor_free = held(inp, Action.FREE_CURSOR)
    cmd = PlayerCommand(
        move_forward=float(held(inp, Action.FORWARD)) - float(held(inp, Action.BACK)),
        move_right=float(held(inp, Action.RIGHT)) - float(held(inp, Action.LEFT)),
        run=held(inp, Action.RUN),
        pour=pressed(inp, Action.POUR),
        let_go=pressed(inp, Action.LET_GO),
        interact=pressed(inp, Action.INTERACT),
    )
    if not cursor_free:
        cmd.look_dx, cmd.look_dy = inp.mouse_dx, inp.mouse_dy
        cmd.take = pressed(inp, Action.TAKE)
        cmd.paint = pressed(inp, Action.PAINT)
    for i in range(SLOT_COUNT + len(PERMANENT_ORDER)):
        if _KEY_1 + i in inp.keys_pressed:
            cmd.select = i if i < SLOT_COUNT else PERMANENT_ORDER[i - SLOT_COUNT]
    return cmd
