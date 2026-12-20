# Grisaille: walkthrough

How to pass each level. The steps follow the route of the automated playthrough tests (`tests/test_level1.py`, `test_level2.py`, `test_level3.py`, `test_finale.py`) and have not been checked by hand yet. The puzzle rules are in [`level_design.md`](level_design.md).

"Ahead", "left" and "right" are as you face when the level starts.

Start the game with `python -m src.main`, or jump to a level with `python -m src.main L2` (`L1`, `L2`, `L3`, `F`).

## Controls

| Key | Action |
|---|---|
| WASD, Shift, mouse | walk, run, look |
| LMB | take a colour with the pipette |
| Q | pour the pipette onto the palette |
| 1–3 | select a slot |
| 4 / 5 / 6 | select permanent yellow / red / blue |
| RMB | paint with the selected colour |
| E | climb, read, board, sail |
| Hold Tab | free the mouse to use the palette and mixing tray |
| X | send the selected colour back to where it came from |
| Esc | pause |
| F11 | fullscreen |

- **Taking:** always LMB, then Q. The pipette holds one colour.
- **Mixing:** hold Tab, drag two colours into the tray, then drag the result to a free slot.
- **Mixes:** yellow + blue = green, yellow + red = orange, red + blue = violet.
- **Aiming:** for the sky, ponds, lilies and raft destinations, put the centre dot on them.

## Level 1: The Strange Garden

### Flowerbed

Solution, left to right: **yellow, red, blue, red, yellow**.

1. Take yellow from the marigolds and the porch lantern. Paint flowers 1 and 5.
2. Take red from both apples and blue from a cornflower. Paint 2 and 4 red, and 3 blue. The gate opens for good.

### Footbridge

3. Take the blue back from the middle flower. The others wilt, which is fine.
4. Behind the gate, take red from the rose. Mix **violet** and paint the broken footbridge.
5. Take yellow from the sunflower and from the dragonfly. You can only catch the dragonfly when it lands low.

### Wall

6. Cross the bridge and take blue from the butterfly when it sits.
7. Mix **green**, paint the ivy on the wall and press E to climb.

### Gazebo and sun

8. Paint the gazebo lantern with your last yellow.
9. Take that yellow back, look up at the sun and paint it.
10. Wait for the colours to return, then go to the girl at the back of the garden. Walk into the crack that opens.

## Level 2: Frenzy of Exultations

Yellow is now permanent (key 4).

### Lift

1. Take red from all three glowing stones.
2. Mix one red with yellow to get **orange**. Paint the lift and step onto it.

### Cracks

The source is the glowing pool near the lift. A is the left node, B the right one, C the back one left of centre and D the back one right of centre.

3. Light the six torches with yellow, three along each side of the field.
4. Move three reds, one at a time:

   | Take from | Paint |
   |---|---|
   | A–C | A–left seal |
   | C–middle seal | D–middle seal |
   | C–D | B–D |

5. Leave D–right seal as it is.
6. Use your two stone reds on source–B, then source–A **last**. The gate opens.

If embers reach C, the bridge burns and the field resets after 5 seconds.

### Island

7. Cross the bridge and take red from the ember band so you can walk over it.
8. Light the two torches by the path, then take both blue flames.
9. Mix **violet** (red + blue) and **green** (yellow + blue).
10. Paint the anchor violet and wait for the island to arrive. Step onto it, paint the vine green and press E to climb.

### Horse

11. Light the lantern by the near right corner of the ditch with yellow.
12. Climb back down and return to the crack field. Take any two reds; the gate stays open.
13. Back on the plateau, paint the empty channel at the far right, leading to the cliff edge.
14. When the horse stops at the edge, paint it with the second red.
15. After the ride, wait for the colours to return and walk into the crack.

## Level 3: Ophelia

Yellow (4) and red (5) are permanent. There are only three blues.

### Ponds

1. Take blue from the forget-me-nots, just left of the start.
2. Go right to the pier and press E to board the raft.
3. Aim at Ophelia and press E to sail to her. Take the blue tear, then aim at the pier and press E to sail back.
4. From the raft, aim at the second pond (to the right) and paint it blue **twice**.
5. Aim at the sluice gate between the ponds and press E to sail through.
6. Take blue from the kingfisher on the branch above you.
7. Paint the third pond blue once. Aim at the next sluice gate and press E, then aim at the jetty and press E.
8. From the jetty, take the blues back: one from the third pond and two from the second.

### Lilies

Solution, starting at the jetty: **green, orange, violet, green, orange**. The reflections in the water show the opposite colours.

9. Paint the nearest lily first and step onto each one as it opens. Mix as you go, because orange needs a free slot.

### Willow

10. On the far bank, take the green back from the fourth lily.
11. Look up and take yellow from the moon so that it goes dark.
12. Aim at the paper lantern next to Ophelia and paint it yellow.
13. Paint the willow green and press E to climb. If it grew upwards, the moon was still lit: take the green back and try again.
14. After the scene, walk into the crack at the far left of the bank.

## Finale: The Starry Night

The Lady takes your permanent colours at the start. Each one you recover is permanent again.

### The Lady

- She sees about 8 m ahead and reacts only to yellow, red and blue that you painted.
- If she gets within 1 m, you return to the checkpoint and your last painted primary colour turns grey. You keep everything else.

### Recovering the colours

1. **Blue:** take it from the well, straight ahead.
2. **Cat:** it sits on the low wall by the square. Walk around the end of the wall and take the green from **behind** it.
3. **Lure:** paint the old cart at the far right end of the street blue when the Lady is near that end. Then run back to the square.
4. **Yellow:** take it from the square lantern while she is busy.
5. **Red:** paint the ivy on the forge wall yellow, then take the red through the open window.

### Windows

Solution, left to right: **green, violet, orange**.

6. Paint all three from the street. A wrong colour brings the Lady. The doors stay open for good.

### Cypress

7. Take the orange back from the right window. The lantern and the forge must be dark too.
8. Go through a house to the cypress. Look up to the right and paint the moon yellow.
9. Paint the cypress green and press E to climb. If it grew sideways, one of those lower lights was still on: take the green back, put the light out and try again.

### Sky

10. On the hill, paint at least one star yellow.
11. Paint the **middle** vortex orange twice, then the **right** one once. Wait for each turn to finish.
12. All three anchors now point down. Paint each one violet.
13. Paint the small figure on top of the hill with any colour. The epilogue begins.
