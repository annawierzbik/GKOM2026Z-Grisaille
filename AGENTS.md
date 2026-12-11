# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Copilot, Cursor…) working in this repository.

## Project

**Grisaille** is a GKOM 2026Z course project: a third-person puzzle game built with OpenGL and Assimp. The painter Lucienne is trapped inside paintings where colours are emotions. She takes colours from objects with a pipette, mixes them on a palette and paints grey objects to solve puzzles. Meanwhile the Lady, her perfect portrait come to life, paints primary colours back to grey.

This repository holds the **art and design**: levels, characters, UI and documents. The game code may live here or in a separate repository.

## Read first

| File | What it is |
|---|---|
| `docs/architecture.md` | **The code architecture & tech spec.** Python 3.11–3.12 + ModernGL + `pygltflib` stack, folder ownership, `src/core/` data contract, and implementation stages. |
| `docs/level_design.md` | **The gameplay spec.** Every puzzle step, interactive object, state, colour rule and the Lady's state machine. Treat it as the source of truth for game logic. |
| `docs/story.md` | Premise, characters, prologue/epilogue dialogue, story beats per level. |
| `docs/ingame_text.md` | Every tutorial card, Lucienne's barks and interaction prompts, with the trigger or object that shows them. |
| `README.md` | Folder structure, object naming, custom properties. |
| `UI/README.txt` | Every UI image, its size, slot coordinates, transition-screen and note-screen layout. |

## Repository layout

```
levels/<L1|L2|L3|F>/   <L>_level.glb (load this), <L>_level.blend (Blender source), sky/ (skybox), plan png
characters/            lucienne.glb, lady.glb, ophelia.glb (rigged + animations), cats, kingfisher, girl
assets/                older per-model libraries (the level files already contain the current versions)
UI/                    HUD, palette, pipettes, buttons, transition screens, notes/, fonts
textures/              grass.png, water.png
docs/                  level_design.md, story.md, world_palette.png
previews/              Blender preview renders (not used by the game)
```

Levels: **L1** *The Strange Garden*, **L2** *Frenzy of Exultations*, **L3** *Ophelia*, **F** *The Starry Night* (finale).

## Loading the levels (Assimp)

- The `.glb` files are glTF 2.0 binary with **embedded textures**. A material's texture path looks like `*0`. Get the texture with `aiScene::GetEmbeddedTexture(path)`. If `mHeight == 0`, `pcData` holds a compressed PNG/JPEG of `mWidth` bytes, so decode it (e.g. with stb_image).
- **Y is up**, 1 unit = 1 m. Meshes are low-poly and **flat-shaded**; keep their split normals and don't smooth them.
- Suggested flags: `aiProcess_Triangulate | aiProcess_FlipUVs` (check your UV convention), plus `aiProcess_LimitBoneWeights` for characters. Avoid `aiProcess_PreTransformVertices`, because it destroys the node hierarchy and object names that the game logic needs.
- **Custom properties** are glTF `extras`. Assimp exposes them as `aiNode::mMetaData` with the same key names. Check the value type (`mValues[i].mType`): booleans, numbers and strings occur.
- Character animations are `aiAnimation`s named after the action. Examples:
  - Lucienne: `idle`, `walk`, `run`, `take`, `take_low`, `paint`, `climb`, `read`, `caught`, `fail`, `stop_dark`.
  - The Lady: `idle`, `walk`, `run`, `search`, `look_around`, `paint`, `cast_long`, `take_palette`.
  - Ophelia: `lie`, `stand_up`.
  - The L2 horse `L2_horse`: Gallop, Walk, Idle, Idle_Headlow, Gallop_Jump, Attack_Kick.

## Naming conventions inside the `.glb` files

All names are English.

### Object prefixes

| Prefix / name | Meaning | Engine handling |
|---|---|---|
| `L1_`, `L2_`, `L3_`, `F_` | level objects (terrain, interactive objects) | render |
| `DECOR_` | decoration | render, no logic |
| `COL_*` | collision mesh | **do not render**; use for collision only |
| `*_glow` | inverted-hull glow around a colour source (property `glow`) | render with front-face culling, additive or emissive; hide when the source loses its colour |
| `SPAWN`, `CHECKPOINT_n` | player start / respawn points | empties |
| `TRIGGER_*` | trigger zones (cutscene, note, tutorial) | empties or boxes; don't render |
| `LADY_PATROL_n`, `LADY_LURE` | the Lady's patrol route / lure point (finale) | empties |
| `LIGHT_*` | light markers | create a light from `light`, `color`, `start_state` |

### Object states and variants

A state change is handled in one of four ways:

1. **Shader state.** `sketch` → `grey` → painted is the same mesh drawn differently: pencil-sketch look, then desaturated texture, then the painted look chosen by `paint_mode` (see *Painting* below).
2. **Transform.** Some objects only move. The L1 footbridge halves rotate from `rot_x_broken` to `rot_x_fixed` (radians, local X). The L1 wicket gate swings on its hinge (`hinge_local`).
3. **Appear in place.** Objects with `visible_at_start: false` (the cracks to the next level, the finale figure sketch) are already placed. Hide them at load and show them when triggered.
4. **Variant models (L2, L3, F).** Separate prefab meshes with `variant: true` and `variant_of: <base object name>`. They sit in a row **outside the map at x ≈ −200**. To switch state, hide the base object and draw the variant with the base object's transform (origins are at the base of each model). Examples:
   - `F_forge_shutters_open` → `F_forge_shutters`;
   - `F_cypress_upright` / `F_cypress_sideways` → `F_cypress`;
   - `L3_willow_upright` / `L3_willow_over_water` → `L3_willow`;
   - `L3_lily_open` → `L3_lily_1…5`;
   - `L2_ivy_ladder` → `L2_vine`;
   - `F_cat_sleeping` → `F_cat`;
   - lantern variants `*_lantern_lit` / `_unlit` / `_sketch`.

### Custom properties

| Property | Meaning |
|---|---|
| `interactive` | the player can target it |
| `paintable` | can be painted; starts as `sketch` or `grey` |
| `accepts` | comma-separated colours the object reacts to, e.g. `"yellow,red,blue"`; any other colour does nothing and returns to the slot |
| `paint_mode` | `tint` or `reveal`: how the object looks once painted (see *Painting* below) |
| `color_source` | the pipette can take a colour from it; give it a highlight/outline |
| `color` | on colour sources: the colour the pipette takes |
| `state` | initial state: `sketch`, `grey`, `closed`, `lit`, `broken`, `full`, `empty`, `drifting`, `watching`, `torn`, … |
| `effect` | what happens when it gets an accepted colour |
| `correct_color` | the colour that solves this object (lilies, windows) |
| `opens`, `owner`, `start_direction`, `rotation`, `order`, `target`, `source`, `remove_when`, `z_by_level`, `pond`, `access` | puzzle-specific data, explained in `docs/level_design.md` |
| `open_variant`, `variants` | on a base object: names of its variant prefabs |
| `variant`, `variant_of` | on a variant prefab: the object it replaces |
| `visible_at_start` | `false` = hidden until triggered |
| `rot_x_broken`, `rot_x_fixed`, `hinge_local` | transform-based states (L1 footbridge, wicket) |
| `note_screen` | path to the full-screen note image, e.g. `UI/notes/note_F_rhyme.png` |
| `comment` | free-text hint for the programmer |

Colour values are always one of `red`, `yellow`, `blue`, `green`, `orange`, `violet`.

### Painting

**Everything about painting is on the node (`node.extras`), never on the material.** An object can be painted if it has `paintable: true`; which colours it reacts to is in `accepts`; how it looks afterwards is in `paint_mode`:

- `tint`: the object can take different colours (flowerbed flowers, lilies, ponds, finale windows, the cart, the figure sketch). Draw the greyscale (luminance) of its texture multiplied by the painted colour.
- `reveal`: the object has one right colour (lanterns, sun, moon, stars, ivy, vine, willow, cypress, torches, channels, the horse…). Draw its texture desaturated until it is painted, then its own texture in full colour.

Before painting, every paintable object is drawn desaturated (`grey`) or as a pencil sketch (`sketch`), whatever its `paint_mode`. A painted object becomes a colour source itself (see `docs/level_design.md`).

Materials don't carry game logic. Two names you may still see:
- `paint`: only on the three finale windows; its texture is already greyscale. Treat it like any other `tint` object.
- `grey_paintable`: a plain grey material on a few paintable objects.

## Game rules agents tend to get wrong

- Colour never disappears: taking a colour moves it into the pipette, and painting moves it from a slot onto the object. Everything is reversible, so the player can never get stuck.
- The palette has **3 slots** for collected colours. Permanent colours are unlimited and separate from the slots. Mixing happens only in the mixing tray.
- Mixes: yellow + blue = green, yellow + red = orange, red + blue = violet.
- The Lady sees and paints over only **primary** colours (yellow, red, blue). Mixed colours are immune. Getting caught sends the player to the last checkpoint. There is no death.
- Plants painted green grow towards the **brightest light** in the area.

## UI

- All in-game text is English. Use `UI/CormorantGaramond-*.ttf` for text and `UI/unifrakturmaguntia.ttf` for titles.
- Slot coordinates are in `UI/palette_slots.txt` and `UI/mixing_tray_slots.txt`. Window and plaque positions on the transition screen are in `UI/README.txt`.
- Note screen: a full-screen black quad at about 65% alpha, the note image centred on top, and "click to close" rendered by the engine.

## Reading properties with pygltflib

All game data is in `extras` on the **node** (the object), not on the mesh or the material:

```python
from pygltflib import GLTF2

gltf = GLTF2().load("levels/L1/L1_level.glb")
for node in gltf.nodes:
    extras = node.extras or {}
    if extras.get("paintable"):
        accepts = extras["accepts"].split(",")      # e.g. ["yellow", "red", "blue"]
        mode = extras["paint_mode"]                  # "tint" or "reveal"
        print(node.name, extras.get("state"), accepts, mode, extras.get("correct_color"))
```

Example node from `L1_level.glb`:

```json
{"name": "L1_flowerbed_flower_1", "mesh": 78,
 "extras": {"interactive": true, "paintable": true, "state": "sketch",
            "accepts": "yellow,red,blue", "paint_mode": "tint", "correct_color": "yellow"}}
```

## Code architecture (Python + ModernGL)

Game code lives directly in this repository (`src/`, `shaders/`, `tests/`, `requirements.txt`). See `docs/architecture.md` for the full technical specification.

- **Stack:** Python **3.11–3.12** (3.11 recommended), `moderngl` (OpenGL 3.3 Core), `glfw`, `PyGLM`, `pygltflib`, `numpy`, `Pillow`, `pytest`, `ruff`. Do **not** use `PyOpenGL` or `pyassimp`.
- **Level loading:** read `.glb` directly with `pygltflib` + `numpy.frombuffer` (glTF `extras` map directly to Python dicts; embedded textures decode via `Pillow`). The naming conventions, node hierarchy, flat-shaded normals, animations and custom properties documented above still apply unchanged.
- **Module boundary:** `src/core/` holds the OpenGL-free data contract (`LevelScene`, `WorldObject`, `InputState`, `UI2DRenderer`) separating `src/render/` + `shaders/` (Engine/Graphics) from `src/gameplay/` + `src/ui/` (Gameplay/UI).
- **Resolution:** 3D renders at native window resolution (target 1920×1080); 2D UI uses a virtual 1920×1080 coordinate system scaled to the window.

## Working in this repo

- **Large binary files.** The repo is plain git without LFS, and the `.glb`/`.blend` files are 20–100 MB. Don't commit generated copies, build outputs or re-exported levels unless asked. Keep any single file **under 100 MB**, because GitHub rejects anything larger.
- **Don't edit `.blend` or `.glb` files programmatically** unless the task is explicitly about the art. Anna owns the art. If a level needs a change (a missing collider, a renamed object), describe it in an issue or a comment for her.
- **Never force-push** to `main`. Other people commit to it.
- Keep commits small and messages in English.
- Keep game code in `src/`, `shaders/` and `tests/`, and ensure `venv/`, `__pycache__/` and test/linter caches stay in `.gitignore`.
