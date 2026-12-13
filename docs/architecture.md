# Grisaille — Code Architecture & Technical Spec

Technical reference for implementing the game code inside this repository. Treat `docs/level_design.md` as the source of truth for gameplay rules and this document as the source of truth for code structure, technology choices and module interfaces.

## 1. Tech Stack & Environment

- **Language:** Python **3.11–3.12** (3.11 recommended for maximum wheel stability). Avoid 3.13/3.14 to prevent missing binary wheels on Windows.
- **Graphics API:** OpenGL 3.3 Core via **`moderngl`**.
- **Dependencies (`requirements.txt`):**
  - `moderngl` — OpenGL 3.3+ rendering context, shaders, buffers, FBOs.
  - `glfw` — OS window, OpenGL context creation, keyboard/mouse input.
  - `PyGLM` (`glm`) — 3D math (vectors, matrices, quaternions; GLSL-compatible).
  - `pygltflib` — glTF 2.0 (`.glb`) scene, node hierarchy, `extras`, skins, animations and binary buffers.
  - `numpy` — fast zero-copy buffer loading (`numpy.frombuffer`) and vectorized collision checks.
  - `Pillow` (`PIL`) — decoding embedded PNG/JPEG textures, UI sprites, skyboxes and rendering `.ttf` fonts to textures.
  - `pytest` — unit tests for pure gameplay logic and contracts.
  - `ruff` — linting and code formatting.
- **Do not use:** `PyOpenGL` (high `ctypes` call overhead) or `pyassimp` (broken Windows DLL packaging and poor glTF `extras`/skinning bindings).

### Setup

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Repository Code Layout

The codebase is split into two independent workstreams separated by a shared, OpenGL-free data contract in `src/core/`:

```text
GKOM2026Z-Grisaille/
├── levels/, characters/, UI/, textures/, docs/   # art & design (do not modify)
├── shaders/                   # [Track A] GLSL .vert / .frag shaders
├── src/
│   ├── main.py                # thin entry point connecting Track A and Track B
│   ├── level_loading.py       # shared glue: loader output + walkable ground for gameplay
│   ├── core/                  # [Shared Contract] pure dataclasses & protocols (no OpenGL)
│   │   ├── types.py           # Color, ObjectState, Transform, AABB, CollisionMesh
│   │   ├── scene.py           # WorldObject, LightObject, TriggerZone, CharacterState, CameraState, LevelScene
│   │   ├── input_state.py     # InputState, WindowControl
│   │   ├── ui_interface.py    # UI2DRenderer protocol
│   │   └── extras.py          # readers for glTF extras (accepts, color)
│   ├── render/                # [Track A] OpenGL, ModernGL, glTF loading, animation, UI rendering
│   │   ├── window.py          # GLFW window & InputState capture
│   │   ├── glb_loader.py      # .glb loader -> LevelScene + GPU meshes/textures
│   │   ├── animator.py        # glTF skeletal animation (skinning matrices)
│   │   ├── renderer3d.py      # scene pass, variants, *_glow, lights, fog, skybox
│   │   ├── postprocess.py     # FBO pipeline (bloom, vignette, fade) & L2 particles
│   │   └── ui_renderer.py     # UI2DRenderer implementation (2D quads + Pillow text)
│   ├── gameplay/              # [Track B] game rules, physics, AI, levels (no OpenGL)
│   │   ├── palette.py         # 3-slot palette, permanent colours, pipette, mixing
│   │   ├── painting.py        # taking/painting colour on world objects, returning it to its source
│   │   ├── session.py         # one level in play: player, camera, target, colours
│   │   ├── physics.py         # player movement, NumPy COL_* collisions, climbing
│   │   ├── camera.py          # 3rd-person camera with obstacle collision
│   │   ├── targeting.py       # nearest interactive object selection
│   │   ├── cutscene.py        # timed sequences written as generators
│   │   ├── lady_ai.py         # the Lady state machine (patrol, LOS, painting over)
│   │   └── levels/            # base.py (shared hooks), level1.py, level2.py, level3.py, finale.py
│   └── ui/                    # [Track B] HUD & screen flow (uses UI2DRenderer only)
│       ├── controls.py        # all key/mouse bindings in one place
│       ├── hud.py             # palette, mixing tray drag-and-drop, pipette, Lady eye, barks
│       ├── screens.py         # menu, pause, notes, tutorials T1-T7, transitions, prologue/epilogue
│       ├── flow.py            # which page is shown and what follows it
│       └── texts.py           # tutorial cards, barks and hints
├── tests/                     # pytest unit tests for src/gameplay/ and src/core/
├── requirements.txt
└── .gitignore
```

## 3. Resolution, Coordinate Systems & Assets

- **3D rendering resolution:** native window resolution (target **1920×1080** Full HD; supports windowed and fullscreen toggle). No downscaled internal rendering.
- **2D UI coordinate system:** virtual **1920×1080** space (`(0, 0)` at top-left, `(1920, 1080)` at bottom-right). `UI2DRenderer` scales sprites, text and mouse coordinates automatically to the active window size so pixel coordinates from `UI/README.txt`, `UI/palette_slots.txt` and `UI/mixing_tray_slots.txt` match directly.
- **3D world conventions:** right-handed, **Y-up**, `1 unit = 1 m` (glTF standard).
- **Asset paths:** always loaded relative to the repository root (e.g. `levels/L1/L1_level.glb`, `UI/palette.png`). Never duplicate assets into build/output folders.

## 4. Data Contract (`src/core/`)

`src/core/` is the only boundary between Track A (Engine/Graphics) and Track B (Gameplay/UI). It must **never** import `moderngl` or `glfw`.

### Frame Lifecycle

1. **Input (Track A):** `Window` polls GLFW events and produces an `InputState` (raw keys, mouse position in virtual `1920×1080`, mouse delta, scroll).
2. **Update (Track B):** Gameplay reads `LevelScene` + `InputState`, updates physics, camera, palette, puzzles and AI, and mutates plain state fields on `LevelScene` (states, colours, variants, transforms, lights, animation names, saturation). Track B controls cursor locking via `WindowControl.set_cursor_locked(bool)`.
3. **Render 3D (Track A):** `Renderer3D` reads `LevelScene` and draws the current state (shader modes, variants, lights, animations, skybox, fog, post-processing).
4. **Render 2D (Track B → Track A):** Track B executes HUD/screen logic and issues draw calls through `UI2DRenderer`; Track A renders them as 2D textured quads.

### Reference Types

The definitions below serve as the initial contract and may be extended as level requirements evolve (coordinate changes to `src/core/` between both tracks).

#### `src/core/types.py`

```python
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from pyglm import glm


class Color(str, Enum):
    NONE = "none"
    YELLOW = "yellow"
    RED = "red"
    BLUE = "blue"
    GREEN = "green"
    ORANGE = "orange"
    VIOLET = "violet"

    @property
    def is_primary(self) -> bool:
        return self in (Color.YELLOW, Color.RED, Color.BLUE)


class ObjectState(str, Enum):
    SKETCH = "sketch"
    GREY = "grey"
    PAINTED = "painted"


@dataclass
class Transform:
    position: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0))
    rotation: glm.quat = field(default_factory=lambda: glm.quat(1.0, 0.0, 0.0, 0.0))
    scale: glm.vec3 = field(default_factory=lambda: glm.vec3(1.0))

    def matrix(self) -> glm.mat4:
        m = glm.translate(glm.mat4(1.0), self.position)
        m = m * glm.mat4_cast(self.rotation)
        return glm.scale(m, self.scale)


@dataclass
class AABB:
    min_pt: glm.vec3
    max_pt: glm.vec3


@dataclass
class CollisionMesh:
    name: str
    aabb: AABB
    # Shape (N, 3, 3), float32: N world-space triangles
    triangles: np.ndarray
    enabled: bool = True
    is_darkness_blocker: bool = False
    extras: dict = field(default_factory=dict)
```

#### `src/core/scene.py`

```python
from dataclasses import dataclass, field
from pyglm import glm
from .types import AABB, CollisionMesh, Color, ObjectState, Transform


@dataclass
class WorldObject:
    name: str
    transform: Transform
    aabb: AABB | None = None
    # Rendering & state (written by Gameplay, read by Renderer)
    visible: bool = True
    state: ObjectState = ObjectState.GREY
    painted_color: Color = Color.NONE
    active_variant: str | None = None       # None = base mesh, else variant node name
    glow_visible: bool = False              # controls matching *_glow inverted hull
    highlighted: bool = False               # shows highlight_ring billboard
    lady_grey_progress: float = 0.0         # 0.0..1.0 noise-mask wipe when Lady paints over
    lady_grey_origin: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0))
    # Raw glTF extras populated by glb_loader
    extras: dict = field(default_factory=dict)


@dataclass
class LightObject:
    name: str
    position: glm.vec3
    color: glm.vec3
    intensity: float = 1.0
    radius: float = 12.0
    enabled: bool = True
    extras: dict = field(default_factory=dict)


@dataclass
class TriggerZone:
    name: str
    position: glm.vec3
    aabb: AABB
    triggered: bool = False
    extras: dict = field(default_factory=dict)


@dataclass
class CharacterState:
    name: str                               # "lucienne", "lady", "ophelia", "L2_horse"
    transform: Transform = field(default_factory=Transform)
    visible: bool = True
    # Gameplay picks the clip and advances the clock; the renderer only samples it.
    animation: str = "idle"
    animation_time: float = 0.0
    animation_loop: bool = True
    # Paint state, for characters that are also paintable objects (L2_horse)
    state: ObjectState = ObjectState.GREY
    painted_color: Color = Color.NONE
    highlighted: bool = False
    extras: dict = field(default_factory=dict)


@dataclass
class CameraState:
    position: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0, 2.0, 5.0))
    target: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0, 1.0, 0.0))
    fov_deg: float = 60.0
    near: float = 0.1
    far: float = 200.0


@dataclass
class LevelScene:
    level_id: str                           # "L1", "L2", "L3", "F"
    objects: dict[str, WorldObject] = field(default_factory=dict)
    lights: dict[str, LightObject] = field(default_factory=dict)
    colliders: dict[str, CollisionMesh] = field(default_factory=dict)
    ground: dict[str, CollisionMesh] = field(default_factory=dict)  # static walkable terrain (COL_* has no floors)
    triggers: dict[str, TriggerZone] = field(default_factory=dict)
    markers: dict[str, Transform] = field(default_factory=dict)  # SPAWN, CHECKPOINT_*, LADY_PATROL_*, LADY_LURE
    characters: dict[str, CharacterState] = field(default_factory=dict)
    camera: CameraState = field(default_factory=CameraState)
    # Global visual state
    level_saturation: float = 0.0           # 0.0 = grisaille, animated to 1.0 on level closure
    fade_alpha: float = 0.0                 # 0.0 = clear, 1.0 = full fade overlay
    fade_color: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0))
    darkness_fog_density: float = 0.0       # boosted near active dark zones
    particles_active: dict[str, bool] = field(default_factory=dict)  # e.g. L2 sparks/smoke
```

#### `src/core/input_state.py`

```python
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class InputState:
    keys_down: set[int] = field(default_factory=set)
    keys_pressed: set[int] = field(default_factory=set)     # true on press frame only
    mouse_down: set[int] = field(default_factory=set)
    mouse_pressed: set[int] = field(default_factory=set)
    mouse_released: set[int] = field(default_factory=set)
    mouse_x: float = 0.0                                    # virtual 1920x1080 space
    mouse_y: float = 0.0
    mouse_dx: float = 0.0                                   # raw cursor delta for camera
    mouse_dy: float = 0.0
    scroll_y: float = 0.0


class WindowControl(Protocol):
    def set_cursor_locked(self, locked: bool) -> None: ...
    def request_close(self) -> None: ...
    def toggle_fullscreen(self) -> None: ...
```

#### `src/core/ui_interface.py`

```python
from typing import Literal, Protocol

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
```

## 5. Parallel Track Responsibilities

### Track A — Engine, Graphics 3D, Shaders & UI Primitives (`src/render/`, `shaders/`)
- **Window & Input:** GLFW window setup, OpenGL 3.3 Core context, `InputState` capture, `WindowControl` implementation.
- **glTF Loader (`pygltflib` + `numpy` + `Pillow`):**
  - Load meshes via `numpy.frombuffer` preserving split normals (flat-shaded look — never smooth normals).
  - Decode embedded textures via `Pillow` and upload to ModernGL textures.
  - Read glTF node hierarchy and `extras`, routing `COL_*` to `LevelScene.colliders`, `LIGHT_*` to `lights`, `TRIGGER_*` to `triggers`, `SPAWN`/`CHECKPOINT_*`/`LADY_PATROL_*`/`LADY_LURE` to `markers`, `*_glow` to hull meshes, and `variant_of` prefabs (located at `x ≈ -200`) into a variant mesh registry.
- **Skeletal Animation:** glTF skinning (`joints`, `weights`, `inverseBindMatrices`, channel interpolation) evaluated per frame and uploaded as bone matrix uniforms for Lucienne, the Lady, Ophelia and `L2_horse`.
- **Shaders (GLSL):**
  - Flat-shaded multi-light Blinn-Phong with dynamic point/directional lights from `LevelScene.lights`.
  - Grisaille state shader: `sketch` pencil-line mode, `grey` desaturation, `painted` full colour or `paint` material tint multiplication, global `level_saturation` blend, and noise-mask grey wipe (`lady_grey_progress`).
  - `*_glow` inverted-hull pass (front-face culling, additive/emissive) and `highlight_ring.png` billboard.
  - Cubemap skybox (`levels/*/sky/sky_*.png`), distance edge fog and black darkness-zone fog.
  - L3 water surface effect & complementary reflections; L2 engine-side sparks/smoke particles.
  - FBO post-processing: Bloom, vignette, screen fade (`fade_alpha`/`fade_color`).
- **2D UI Renderer:** `UI2DRenderer` implementation mapping virtual `1920×1080` coordinates to the current framebuffer, plus cached Pillow text textures using `UI/CormorantGaramond-*.ttf` and `UI/unifrakturmaguntia.ttf`.
- **Standalone testing:** Free-cam + debug hotkeys to toggle object states, lights, variants and animations directly on `.glb` files without needing puzzle scripts.

### Track B — Gameplay, Physics, Levels, AI & UI Flow (`src/gameplay/`, `src/ui/`)
- **Colour System:** 3-slot palette, permanent colours, pipette (take/pour), mixing tray rules (`yellow+blue=green`, `yellow+erd=orange`, `red+blue=violet`), full reversibility ("colour never disappears").
- **Physics & Collisions (`NumPy`):** Lightweight custom character controller (player capsule/cylinder, gravity, slope/ground raycast, climbing ladders/vines/branches) using AABB broad-phase + vectorized triangle checks against `LevelScene.colliders` (`COL_*`). Supports disabling `COL_darkness_*` colliders when lit.
- **Camera & Targeting:** Third-person follow camera with collision pull-in near walls; nearest reachable `interactive` object selection in front of Lucienne.
- **Controls & UI Logic:** Centralized key/mouse bindings (`src/ui/controls.py`), interactive HUD (palette clicks, mixing tray drag-and-drop using `UI/palette_slots.txt` and `UI/mixing_tray_slots.txt`, pipette indicator, Lady eye indicator, subtitles/barks, world interaction prompts), main menu, pause, readable notes (`note_screen`), tutorial cards (`T1`–`T7`), level transition screens and prologue/epilogue slides (`UI/story/order.txt`).
- **Level Puzzle Scripts:** Complete implementation of all puzzles and closures in `L1`, `L2`, `L3` and `F` per `docs/level_design.md`, plus engine-driven in-level cutscenes.
- **The Lady AI (Finale):** State machine (Patrol along `LADY_PATROL_*`, 8 m / 120° LOS cone detecting primary colours only, painting over in 2 s, catching at 1 m with checkpoint respawn, cat-tracking hook).
- **Standalone testing:** `pytest` unit tests for pure logic (palette/mixing, L1 flowerbed, L2 crack graph, L3 sluices/lilies, F vortex gears, Lady state machine) and a simple debug collider/box view for testing movement before shaders are finished.

## 6. Implementation Roadmap

Build a **Vertical Slice (MVP) of Level 1 first**, then expand to L2, L3, Finale and polish.

| Stage | Track A (Engine & Graphics) | Track B (Gameplay & UI) | Sync Milestone |
|---|---|---|---|
| **0. Setup** | Repo scaffold, `requirements.txt`, `.gitignore`, `src/core/` contract, empty GLFW+ModernGL window | Review `src/core/` contract, initial `pytest` setup, `controls.py` skeleton | Empty window runs on both machines; `pytest` passes |
| **1. Foundation** | Static `.glb` loader (`pygltflib`+`numpy`), `extras` & `COL_*` extraction, basic lit shader + debug collider view | Pure palette/pipette/mixing logic (+ tests), player movement, `COL_*` collisions, 3rd-person camera, targeting | Lucienne moves and collides inside `L1_level.glb` |
| **2. Level 1 MVP** | Skeletal animation (`lucienne.glb`), Grisaille shader (`sketch`/`grey`/`paint`/closure), dynamic lights, `*_glow`, highlight billboard, skybox, darkness fog, `UI2DRenderer` | Interactive HUD (palette + mixing tray drag-and-drop), all L1 puzzles, tutorials `T1`–`T6a`, notes, menu/pause/prologue/transition screens | **Playable MVP:** full L1 playable from Menu & Prologue to L2 crack |
| **3. L2, L3 & Finale** | Variant swapping (`variant_of`), remaining character rigs (`L2_horse`, `ophelia`, `lady`), FBO post-processing (Bloom, vignette, fade), Lady noise-mask grey shader, L2 particles, L3 water | L2 puzzles (lift, crack graph, cold flames, horse), L3 puzzles (sluices, lily bridge, willow light rule), Finale puzzles (cat, windows, cypress, vortices) + Lady AI & cutscenes | Full game playable from Prologue through Epilogue |
| **4. Polishing** | Lighting/Bloom tuning, performance profiling (target ≥ 30–60 FPS), shader edge cases | Gameplay & Lady parameter tuning, softlock verification, optional audio (`miniaudio`) | Release-ready build |

## 7. Git & Code Conventions

- **Branches:** work on feature branches (`engine/<feature>` for Track A, `gameplay/<feature>` for Track B) and merge into `main` at small, working increments. `main` must always run.
- **Ignore build/runtime artifacts:** never commit `venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/` or IDE folders.
- **Typing & Tests:** keep full type annotations on `src/core/` and public module APIs; add `pytest` unit tests for puzzle/inventory rules.
- **Art boundary:** never edit `.glb` or `.blend` files programmatically. Keep every committed file under GitHub's 100 MB limit.
