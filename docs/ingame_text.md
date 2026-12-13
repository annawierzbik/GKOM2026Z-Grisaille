# Grisaille — in-game text

All text the player reads during gameplay, outside the story slides (`UI/story/`) and the readable notes (`UI/notes/`). Render it in the engine with `UI/CormorantGaramond-600-normal.ttf` (titles, prompts, Lucienne's lines) and `UI/CormorantGaramond-500-italic.ttf` (tutorial body text).

`[KEY]` marks a key or mouse button to fill in once the controls are decided.

## Tutorial cards

Each card is shown **once**, centred on the `UI/panel.png` parchment over a dimmed screen (same as the note screen), and closed with a click or E/Esc. Title in the semibold font, body in italic.

| # | When it appears | Title | Text |
|---|---|---|---|
| T1 | L1, the first time a colour source (`L1_lantern`, the porch lantern) is highlighted | The Pipette | Colours are emotions — and they can be taken. Aim at something glowing and draw its colour out with the pipette [KEY]. |
| T2 | L1, right after the first colour is taken | The Palette | The pipette holds one colour. Pour it onto your palette [KEY] — you have three slots. |
| T3 | L1, the first time a paintable sketch is highlighted (`L1_flowerbed_flower_1…5`) | Painting | Choose a colour on the palette and paint something grey [KEY]. Not everything accepts every colour. |
| T4 | L1, entering `TRIGGER_tutorial_mixing` | Mixing | Drag two colours into the mixing tray. Yellow and blue make green. Yellow and red make orange. Red and blue make violet. Mixing uses up both colours. |
| T5 | L1, the first wrong flowerbed arrangement (all 5 flowers painted, wrong order) | Nothing is lost | Every colour can be taken back with the pipette. You can always try again. |
| T6a | End of L1 (entering `TRIGGER_final`, before the crack `L1_crack` appears) | Joy | Joy is yours now. Yellow stays on your palette for good — it never runs out. |
| T6b | End of L2 (`TRIGGER_final`, before `L2_crack`) | Anger | Anger is yours now. Red stays on your palette for good — it never runs out. |
| T6c | End of L3 (`TRIGGER_final`, before `L3_crack`) | Sadness | Sadness is yours now. Blue stays on your palette for good — it never runs out. |
| T7 | Finale, right after the cutscene at `TRIGGER_lady_takes_palette` | The Lady | The Lady sees only pure colours — yellow, red and blue. Mixed colours are safe from her. |

## Lucienne's lines

Short barks shown as a subtitle near the bottom of the screen for about 2.5 s (no speaker name). Where there are two variants, pick one at random. Don't repeat the same bark more often than once every ~10 s.

| Situation | Line(s) |
|---|---|
| Walking into a dark zone (blocked by `COL_darkness_*`; in L2 also the unlit crack field and the edge after taking the cold flames) | "I can't see anything here." / "Too dark. I need light." |
| Painting an object with a colour it doesn't accept (the colour returns to the slot) | "No… not this one." / "It doesn't want this colour." |
| Trying to take a colour with a full pipette | "My pipette is full." |
| Pouring onto the palette when all three slots are full | "No room on my palette. I should mix something — or let a colour go." |
| The very first colour taken in the game (L1) | "It's warm." |
| Finale: the Lady notices her (eye indicator switches to `lady_eye_sees`) | "She's looking at me." |
| Finale: caught by the Lady | "She found me." |
| Finale: respawn at `CHECKPOINT_1` after being caught | "Again. Carefully this time." |

## Interaction prompts

Shown above the highlighted object, next to the key: `[KEY] Take colour`

| Prompt | Shown on |
|---|---|
| Take colour | objects with `color_source` |
| Paint | objects with `paintable` (when a colour is selected) |
| Read | notes (objects with `note_screen`) |
| Climb | grown ladders / vines / branches (L1 ivy, L2 vine, L3 willow, finale cypress) after they are painted green |
| Board | L3 raft, from the pier or the jetty |
| Sail | on the raft: sluice gates (at equal water levels), Ophelia, and the pier when at Ophelia |
| Step ashore | on the raft: the pier, or the jetty when pond C is full |
| Open | the L1 wicket gate from the inside, house doors in the finale once unlocked |
