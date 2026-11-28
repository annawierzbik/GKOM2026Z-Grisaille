GRISAILLE - UI graphics (PNG, transparent background; generated in Gemini, cut out and resized)

HUD
- palette.png (660x460) - 3 large slots for collected colours + 3 small ones for permanent colours; coordinates in palette_slots.txt
- paint_<colour>.png (160x160) - paint blob placed in a slot: red, yellow, blue, green, violet, orange; paint_slot_empty.png = empty wooden slot
- mixing_tray.png (480x180) - 2 inputs + result; coordinates in mixing_tray_slots.txt
- pipette_empty.png + pipette_liquid_mask.png (white liquid mask inside the glass tube - multiply by the colour in the engine), or the ready-made pipette_<colour>.png
- lady_eye_closed / lady_eye_watchful / lady_eye_sees .png - "the Lady sees you" indicator (3 states)
- highlight_ring.png - ring over an object in reach (best as a billboard with a gentle pulse)
- note_background.png (700x900), panel.png (900x640) - backgrounds for notes and the pause/settings panel

MENU
- logo.png
- button.png / button_hover.png - blank button (text rendered in the engine), or the ready-made button_new_game / button_continue / button_settings / button_quit (each also with _hover)

LEVEL TRANSITION SCREENS
- transition_frame.png (1600x1000) - frame with a brass plaque; picture window: x 182-1417, y 137-812 (1235x675, the aspect of the paintings); plaque: centre (799,903), 691x109 - title in the upper half, italic caption in the lower half
- transition_L1/L2/L3/F.png (1600x1000) - finished transition screens: painting in the frame + title and caption on the plaque
- painting_L1/L2/L3/F.png (1408x768) - the paintings alone, if you want to compose the screen in the engine (e.g. animated); draw the painting UNDER the frame, cropped to the window

READABLE NOTES (shown after clicking a note in the world)
- notes/<name>.png (700x900, transparent torn edges) - enlarged note in the centre of the screen
- background: full-screen black quad, alpha ~0.65, under the note; note fades in (~0.2 s); close with click or E/Esc; render a "click to close" hint at the bottom in the engine
- every note object in the levels has the property note_screen with the path to its image:
  L2_note -> UI/notes/note_L2.png
  L3_note_A -> UI/notes/note_L3_A.png
  L3_note_jetty -> UI/notes/note_L3_jetty.png
  F_note_rhyme -> UI/notes/note_F_rhyme.png
- preview: _mockup_note.png

FONTS (SIL Open Font License, free to use in the game)
- CormorantGaramond-600-normal.ttf, CormorantGaramond-500-italic.ttf - main font (buttons, plaques, notes)
- unifrakturmaguntia.ttf - titles (blackletter)
- im-fell-english.ttf - alternative old-style font

_mockup_*.png - layout mockups (HUD, menu, note), not for the game.

STORY SLIDES (prologue and epilogue)
- story/prologue_NNx.jpg, story/epilogue_NNx.jpg (1920x1080) - full-screen story slides with the text already on them; one line of dialogue or narration per slide
- show them in the order listed in story/order.txt (file, speaker or "narration", text); advance on click / Space / Enter
- the number is the frame, the letter is the line on that frame (e.g. prologue_05a..05d share one image) - a short crossfade between different frames, an instant cut or a quick text fade between letters of the same frame
- prologue plays before L1; the epilogue plays after the finale and ends with epilogue_09_credits.jpg
