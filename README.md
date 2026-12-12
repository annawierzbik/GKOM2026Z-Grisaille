# Grisaille — art and levels

A GKOM 2026Z course project built in OpenGL and Assimp. The painter Lucienne is trapped inside paintings where colours are emotions, and the game is low-poly gothic in a Burton-like style.

Team:
- Anna: story and art.
- Michał Iwanow-Kołakowski and Maciej Cieślik: code.

This repository holds the finished levels, assets, characters and UI. Everything is in English: in-game text, file names, and object names and custom properties inside the `.glb` files.

Using AI coding agents? See [`AGENTS.md`](AGENTS.md).

## Cloning

The repository is about 670 MB of plain git, without LFS, so the first clone takes a while. After that, use `git pull`:

```
git clone https://github.com/annawierzbik/GKOM2026Z-Grisaille.git
```

## Structure

| Folder | Contents |
|---|---|
| `levels/L1` … `levels/F` | `*_level.glb` (load this in the engine), `*_level.blend` (Blender source), `sky/` (equirectangular `sky_panorama.png` + 6 cube faces `sky_px/nx/py/ny/pz/nz.png`), level plan |
| `characters/` | Lucienne (+ animation sheet), the Lady, Ophelia, the girl (L1), the kingfisher (L3, perched + flight), the cat (F, awake + sleeping) |
| `assets/` | libraries of individual models (older sets; the current versions are inside the levels) |
| `UI/` | HUD, palette, pipettes, the Lady's eye, menu, transition screens, readable notes, fonts, and `story/` with the prologue and epilogue slides (play order in `story/order.txt`). **Read `UI/README.txt` first** |
| `textures/` | `grass.png`, `water.png` |
| `docs/` | `ingame_text.md`: tutorial cards, Lucienne's lines and interaction prompts with their triggers; `story.md`: premise, characters, prologue/epilogue dialogue and story beats; `level_design.md`: the puzzles, interactive objects and the Lady's behaviour (this one is authoritative for gameplay); `world_palette.png` |
| `previews/` | preview renders from Blender |

Levels:
- **L1** *The Strange Garden* (after Mehoffer)
- **L2** *Frenzy of Exultations* (after Podkowiński)
- **L3** *Ophelia* (after Millais)
- **F** *The Starry Night* (after van Gogh)

## Conventions in the `.glb` files

### Object name prefixes

- `L1_`, `L2_`, `L3_`, `F_`: level objects (terrain, interactive objects).
- `DECOR_`: decoration.
- `COL_*`: collision meshes. They are invisible in the game.
- `SPAWN`, `CHECKPOINT_n`, `TRIGGER_*`, `LADY_PATROL_n`, `LADY_LURE`: empty marker objects.
- `LIGHT_*`: light markers.

State variants of objects, for example `F_forge_shutters_open` or `L3_willow_upright`, sit outside the map at x ≈ −200 with `variant: true` and `variant_of: <base object>`. Swap them in from code at the base object's transform. See `AGENTS.md` for all the ways states are handled.

### Custom properties

They are stored in glTF `extras` and read in Assimp through `aiNode::mMetaData`.

| Property | Meaning |
|---|---|
| `paintable` | can be painted; starts grey or as a sketch |
| `accepts` | comma-separated colours the object reacts to, e.g. `yellow,red,blue` |
| `paint_mode` | `tint` (greyscale × painted colour) or `reveal` (own texture appears in full colour) |
| `color_source` | the player can take a colour from it with the pipette; needs a highlight or outline in the engine |
| `color` | on colour sources: the colour the pipette takes |
| `interactive` | the player can interact with it |
| `state` | initial state: `sketch`, `grey`, `closed`, `lit`, `broken`, `full`/`empty`, … |
| `accepts`, `effect`, `opens`, `correct_color`, `owner`, `start_direction`, `rotation`, `order` | puzzle logic, described in `docs/level_design.md` |
| `open_variant`, `variants` | names of the variant objects to swap in |
| `variant`, `variant_of` | on variant prefabs: the object they replace |
| `visible_at_start` | `false` = hidden until triggered |
| `collision` | on `COL_*` meshes |
| `glow` | on `*_glow` hull meshes (inverted-hull glow around colour sources) |
| `note_screen` | path to the readable note image in `UI/notes/` |
| `light`, `color`, `start_state` | on `LIGHT_*` markers |
| `comment` | free-text note for the programmers |

### Other notes

- 1 unit = 1 m.
- Y is up, which is the standard glTF export.
- Textures are embedded in the `.glb` files.
- Map edges have no border geometry. Fade them out with fog in the shader.
- The L2 horse (`L2_horse`) has these animations: Gallop, Walk, Idle, Idle_Headlow, Gallop_Jump and Attack_Kick.

## Sources and licences

- 3D models: generated with Meshy and processed in Blender.
- The horse: Quaternius, CC0.
- UI graphics and transition paintings: generated with Gemini, then cut out and composed.
- Fonts: Cormorant Garamond, IM FELL English and UnifrakturMaguntia, all under the SIL Open Font License.
