"""Shared, OpenGL-free data contract between Track A (render) and Track B (gameplay/ui)."""

from .input_state import InputState, WindowControl
from .scene import (
    CameraState,
    CharacterState,
    LevelScene,
    LightObject,
    TriggerZone,
    WorldObject,
)
from .types import AABB, CollisionMesh, Color, ObjectState, Transform
from .ui_interface import FontRole, TextAlign, UI2DRenderer

__all__ = [
    "AABB",
    "CameraState",
    "CharacterState",
    "CollisionMesh",
    "Color",
    "FontRole",
    "InputState",
    "LevelScene",
    "LightObject",
    "ObjectState",
    "TextAlign",
    "Transform",
    "TriggerZone",
    "UI2DRenderer",
    "WindowControl",
    "WorldObject",
]
