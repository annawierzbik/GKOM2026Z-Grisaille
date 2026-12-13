# Implementation plan: L2, L3 and the finale

Plan for roadmap stage 3 in [`architecture.md`](architecture.md), Track B. Puzzle rules come from [`level_design.md`](level_design.md) and are not repeated here. This document covers how to build them on the code that exists, what the level files are missing, and in what order to work.

Facts marked **(checked)** were measured on the real `.glb` files with the game's own collision code.

## Status (13 December 2026)

Steps 0–5 are implemented, with the first option of every decision in section 10. Each level has a playthrough test on its real `.glb` file. Left to do:

- step 6: a full run by hand and tuning, above all the Lady's speeds and sight. The finale playthrough test runs with her switched off; her behaviour is tested separately;
- the requests in section 9. `fade_alpha` is now drawn by the UI (`ui/flow.py`), so Track A can skip it;
- the Lady's appearances in L2 and L3, and the dragonfly in the last scene: those level files don't contain the models;
- a settings page: the menu has no Settings button yet.

## 1. Starting point

**Done for L1 and reusable:** player physics, camera, targeting, palette with mixing, `PaintSystem` (pigments remember their origins), `Session`, the `LevelScript` hooks, the event list for the UI, and a test bot that plays a level through `PlayerCommand`.

**Not done, although L1's puzzles are.** These are stage 2 leftovers, and every level needs them:

- no HUD, notes, cards, menu or transitions: events are only printed to the console;
- `LevelFinished` is emitted, but nothing loads the next level;
- the player is drawn as a wireframe box, and character animations are not played (Track A);
- the temporary `M` key mixes only two slots. **L2 can't be started without mixing permanent yellow with a slot.**

The 2D UI renderer is ready on `origin/grafika` (`5c0ccc6`) and merges into `engine` without conflicts.

## 2. Order of work

Each step ends with a passing playthrough test. L2, L3 and F can be started directly with `python -m src.main L2`, so the UI work can run in parallel.

| # | Step | Depends on | Size |
|---|---|---|---|
| 0 | Shared groundwork (section 3) | – | M |
| 1 | L2 | 0 | L |
| 2 | L3 | 0 | L |
| 3 | Finale puzzles, without the Lady | 0; light rule from 2 | L |
| 4 | The Lady and her cat | 3 | M |
| 5 | Game flow and HUD | `grafika` merged | L |
| 6 | Full run L1 → epilogue, tuning | all | M |

If time runs short, cut in this order: the ride and Ophelia cutscenes (replace with a fade), the Lady's story appearances in L2 and L3, the cat leading the Lady to the player. Don't cut a puzzle.

## 3. Step 0: shared groundwork

| Change | File | Needed for |
|---|---|---|
| Merge `origin/grafika` | – | step 5 |
| Temporary `M` key also mixes a permanent colour with a slot | `main.py` | playing L2 by hand before the HUD exists |
| Cards `T6b`, `T6c`, `T7`; barks for seen, caught, respawn | `events.py` | L2, L3, F |
| Move L1's closure (saturation → permanent colour → card → crack → `LevelFinished`) into `levels/base.py` | `base.py`, `level1.py` | L2, L3 |
| Move L1's "don't re-enable a barrier while the player stands in it" into a helper | `base.py`, `level1.py` | L2 embers, L3 |
| Let a script set a target shape: distance to a line segment instead of the bounding box | `targeting.py` | L2 channels |
| Let a script mark objects as picked by looking at them, with a maximum distance | `targeting.py` | L3 ponds, tear, paper lantern |
| `carry_player`: a moving platform that takes the player with it | `session.py` | L2 lift, L3 raft |
| A simple timed sequence (move, animate, fade, wait) with input off | new `gameplay/cutscene.py` | all closures, the Lady's intro |
| `can_let_go` hook | `base.py`, `session.py` | preventing dead ends |

Scripts can fix missing node properties by editing `obj.extras` in their constructor, so no `.glb` change blocks this work.

**Why channels need the segment shape (checked):** channels are diagonal, so their boxes overlap heavily. At node C four channels are in reach at once, including D–P2, which doesn't touch that node.

## 4. Step 1: L2, *Frenzy of Exultations*

New files: `levels/level2.py`, `tests/test_level2.py`.

### Pure logic, tested first

- `heated_nodes(filled)`: nodes reached from S through filled channels.
- `seals_melt(filled)`: P1, P2 and P3 reached, C not reached.
- `horse_route(lantern_lit, l3_k_filled)`: full loop, back and forth S2–L3, or run to K.

With six reds, the solution in the design document is the only one that heats all seals without reaching C **(checked)**. Three other layouts heat all seals *through* C, so the two rules collide. The plan: if C is hot, the bridge burns and the seals don't melt.

### Build order

1. **Lift.** Orange raises `L2_lift` from `z_bottom` to `z_top`. It carries the player and provides a pad to stand on. Taking the orange is allowed only while standing on it, otherwise the player is stranded 8 m up.
2. **Darkness over the field.** An empty channel is hidden until the nearest torch is lit; filled ones always show. There is no `COL_darkness_*` in this level, so this is visibility only.
3. **Cracks.** Recompute heat whenever a channel changes. C hot starts a 5 s timer, then every channel is washed and the starting reds return. Success opens the gate for good (hide `L2_gate`, disable `COL_gate`).
4. **Bridge.** Add a deck pad over the gap, from about z = −49 to −55.5.
5. **Ember band.** Taking red cools it and disables `COL_ember_band`. Painting blue puts it out, also passable; taking the blue brings the embers back.
6. **Anchor and island.** Violet moves `L2_island` to `ISLAND_target`, disables `COL_chasm` and adds a pad. Anchor and vine can't be targeted in the dark (no flame or torch lit on C2).
7. **Vine.** Same as the L1 ivy: `follow_path` up 10 m, colour returned only at the bottom. Variant `L2_ivy_ladder` fits, because the base object is scaled ×2 vertically **(checked)**.
8. **Horse.** It is loaded as a character, which targeting and painting don't see. Add an invisible stand-in `WorldObject` that follows it and copy its paint state back. It is paintable only when stopped at K.
9. **Closure.** Ride from K over `COL_D_north` to the crack at z = −106, then the shared closure with red and `T6b`. `TRIGGER_final` is at K itself, so it must be ignored until the horse is calm.

### Tests

Full playthrough; wrong crack order burns and resets; blue wasted on the embers is recoverable; `L3–K` filled without the lantern does nothing; random actions never lose a colour.

## 5. Step 2: L3, *Ophelia*

New files: `levels/level3.py`, `tests/test_level3.py`.

### Pure logic, tested first

- **Pond:** base level plus a stack of blue pigments, 0–2 in total. Blue: +1. Pipette: −1, only if the stack isn't empty. Red: removes a blue and sends it home, or lowers the base if there is none.
- `can_sail(a, b)`: neighbouring ponds with equal levels.
- `brightest_light(lit)`: moon before paper lantern. A fixed order is easier to test than light intensities. The finale reuses it.

`PaintSystem` holds one pigment per object, so a pond needs a small extension: an object that can be painted repeatedly and gives its pigments back one at a time.

### Build order

1. **Block the west path.** From the start the player can simply walk around pond A to bank E and the exit **(checked)**. One blue from the forget-me-nots is then enough for the willow, which skips puzzles 1 and 2. One invisible wall at x 0–6, z ≈ −20.5 closes it, and the banks of A, B and C stay connected **(checked)**.
2. **Ponds.** Animate the water to the heights in `z_by_level`. Move the raft with its pond and level the sluice water when two ponds match.
3. **Raft.** Board with E and sail with `carry_player`. Open `COL_sluice_*` only for the crossing. Boarding is always allowed; stepping onto the jetty needs C = 2.
4. **Raft stop next to Ophelia.** `RAFT_A` is about 10 m from the tear, so the script adds a second stop in pond A.
5. **Kingfisher.** Can be taken only with the raft in B at level 2.
6. **Recovering blue.** From the jetty, pond B is over 10 m away. Ponds are therefore picked by looking at them (limit about 15 m).
7. **Lilies.** The right colour swaps in `L3_lily_open` and adds a pad, and the script opens a corridor in `COL_river`. A wrong colour must return to its slot, so the check belongs in `can_paint`. A lily can't be emptied while the player stands on it or is still on the bridge.
8. **Willow.** Choose the variant from `brightest_light` at the moment of painting. The moon and the paper lantern are picked by looking at them.
9. **Closure.** The grown bough reaches z ≈ −21, but Ophelia lies at z = −16 and `TRIGGER_final` starts at −18 **(checked)**. Start the cutscene at the end of the bough, not at the trigger. `stand_up`, then the shared closure with blue and `T6c`.

### Tests

Full playthrough; the clever route gives only two blues but can be repaired; a willow painted under the moon grows upwards and can be undone. **Most important:** a search over all states (levels, raft, position, where each blue is) proving the exit is always reachable. This level is the easiest one to get stuck in, for example on the jetty after sending all the blues home.

## 6. Step 3: finale puzzles

New files: `levels/finale.py`, `tests/test_finale.py`. Build this step with the Lady standing still.

### Pure logic, tested first

- `rotate(directions, i, locked)`: a vortex turns 90° clockwise, its neighbours the other way. A move that would turn a stitched vortex is refused, since the gears are jammed.
- Every one of the 64 positions is reachable, and V2, V2, V3 is a shortest solution **(checked)**.
- `brightest_light` with the order: lantern, forge, blacksmith's window, moon.

### Build order

1. **Intro.** `TRIGGER_lady_takes_palette` already contains `SPAWN`, so it fires on the first frame. Clear the permanent colours, play the cutscene, show `T7`.
2. **Recovering colours.** Taking from the well, lantern or hearth adds that colour to `palette.permanent`. The existing `pour` then absorbs it without using a slot.
3. **Cat.** Can be taken only from behind (z > −3). Use the variant `F_cat_sleeping`; the green goes into a slot.
4. **Forge.** Yellow on the ivy swaps in `F_forge_shutters_open` for good. The hearth is 2.6 m behind the wall, so it needs a longer reach, only through the open window.
5. **Windows and doors.** Wrong colours are handled like the lilies. Houses have one solid collider each, so once a door is open replace it with wall segments that leave the doorways free. Doors stay open after the colour is taken back.
6. **Cypress.** `F_cypress_upright` is climbed with `follow_path` past `COL_cliff` (8 m) onto the plateau. Reaching it activates `CHECKPOINT_1`.
7. **Sky.** Anchors can't be targeted until stars are lit. Orange is used up by each rotation, so the vortex can be painted again. Rotate only the vortex: the renderer already moves its anchor, but the script must update the anchor's bounding box for targeting.
8. **Ending.** Three stitched anchors hide `F_rip` and show the figure. Painting it: dragonfly, fade to white, `LevelFinished("F")`.

## 7. Step 4: the Lady

New files: `gameplay/lady_ai.py`, `tests/test_lady_ai.py`. Keep it independent of the finale script: input is positions and visible colours, output is state and movement.

- **States:** patrol → go to colour → paint over (2 s) → patrol. Catching within 1 m works from any state. Add "go to player" for the cat last.
- **Sight:** 8 m, 120°, `segment_hit` for walls. Speeds come from the table in `level_design.md`.
- **Movement:** straight lines between patrol points and the target. The street is open, so there is no pathfinding; check that no leg crosses a house.
- **Lure:** for the cart she walks to `LADY_LURE`, not into its collider.
- **What she reacts to:** only primaries *the player painted*. Otherwise she would put out the lantern, hearth and well herself and the player could never recover those colours.
- **Painting over:** raise `lady_grey_progress`, then `paint.wash`.
- **Catching:** fade, respawn at `SPAWN` or `CHECKPOINT_1`, wash the last primary-painted object. Recovered colours and open doors stay.
- **For the HUD:** an eye state of closed, watchful or sees.

Tests: ignores mixed colours and natural sources; goes to the nearest; doesn't see through houses; the cart lure leaves enough time to take the lantern; a caught player keeps their progress.

## 8. Step 5: game flow and HUD

1. `ui/hud.py`: palette, mixing tray with drag and drop, pipette, prompts, barks, the Lady's eye. This removes the `M` key and the window-title readout.
2. `ui/screens.py`: notes and cards first, then transitions, pause, menu, prologue and epilogue.
3. `main.py`: on `LevelFinished`, show the transition, release the old GPU resources, load the next level and create a new `Session`. The cards already seen must be carried over, because each is shown once per game.
4. New prompts that `ingame_text.md` lacks: sailing the raft, mounting the horse.

## 9. Requests for others

None of these block the puzzle logic.

**Track A (Michał):**
- skinning for `lucienne`, `lady`, `ophelia`, `L2_horse`, plus drawing Lucienne;
- paint state on characters (the horse stays in its own colours today);
- fields the renderer doesn't read yet: `fade_alpha`, `lady_grey_progress`, `darkness_fog_density`, `particles_active`;
- a hot look for channels connected to S, different from plain red.

**Level files (Anna).** Workarounds are in the scripts, so these are cleanups:

| Level | Problem | Workaround |
|---|---|---|
| L2 | Open gap under the lift shaft (x 23–27, z −19): the player can walk out of the starting island **(checked)** | invisible wall |
| L2 | `L2_ember_band` isn't `paintable`, so blue can't put it out | set `paintable` and `accepts: "red,blue"` in the script |
| L3 | Bank E is reachable on foot **(checked)** | invisible wall; a visible obstacle such as thorns would look better |
| L3 | The bough ends about 5 m before Ophelia | start the cutscene early |
| F | `F_lantern` isn't `paintable`, though the design accepts yellow | set it in the script |
| F | Houses have no interior colliders | built in the script |

## 10. Decisions to confirm

The plan uses the first option in each case.

1. **L3 shortcut:** is the walk to bank E a mistake? *Block it* / leave it, making puzzles 1 and 2 optional.
2. **Finale shortcut:** the cypress can be reached without opening any house, through a gap behind the forge at x 56–62 **(checked)**. The design calls the houses a "shortcut", so this may be intended. *Leave it open* / block it, which makes the rhyme puzzle mandatory.
3. **L2, seals heated while C is hot:** *the bridge burns* / the gate opens anyway.
4. **Finale, turning a vortex next to a stitched one:** *refused* / the stitched one stays and the rest turn.
