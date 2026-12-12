# Grisaille — level design

Nov 8, 2026 · Anna

Implementation spec for the four levels: every puzzle step, the interactive objects with their states and effects, and the Lady's behaviour. Story and dialogue live in the script document.

Object names in `code` match the object names in the `.glb` files (`levels/*/*_level.glb`).

## Shared systems

The puzzles come from the fact that colour is a limited resource: you collect it from the world, carry it, and decide where to spend it. An object always reacts to a colour the same way, regardless of the level.

**Palette (inventory)**

- **3 slots for colours collected in the level.** Each slot holds one colour for one painting.
- **Permanent colours** sit on the palette outside the slots and are unlimited. Each level permanently unlocks the colour of its emotion. At the start of the game: none.
- **Mixing only on the palette:** drag two colours into the mixing tray → a mix in one slot. It uses up both collected colours; a permanent colour is not used up. Yellow + blue = green, yellow + red = orange, red + blue = violet.

**Pipette and painting**

- **The pipette takes colour:** taking a colour from an object moves it into the pipette (from which the player pours it onto the palette), and the object turns grey and loses its effect (a lantern goes out, water stops).
- **Painting moves colour:** the colour from a slot goes onto the object and the slot is freed. A painted object becomes a source itself, from which the colour can be taken again.
- **Colour never disappears.** Everything can be undone, so the player can never get stuck.

**Interactive object states:** sketch (outline, no effect) → grey (solid, no effect) → painted with colour X (effect X works, if the object accepts it). A colour that is not on the object's list does nothing and returns to the slot.

**Palette UI** (left to right, at the bottom of the screen):

- **Palette:** 3 slots and the permanent colours. Clicking a colour selects it for painting.
- **Mixing tray** next to the palette: the player drags two colours from the palette into it, the mix appears in the tray, and the player drags it back to a free slot. A permanent colour dropped into the tray also stays on the palette.
- **Pipette** to the right of the palette: holds one colour taken from the world and shows it. The colour stays in the pipette until the player **pours it onto the palette** (into a free slot). Only then can it be used for painting or mixing. A full pipette cannot take another colour, so it has to be emptied first.

**Colour rules**

| Emotion | Colour | Permanently unlocked | Rule | Typical effects |
| --- | --- | --- | --- | --- |
| Joy | yellow | after level 1 | lights up and opens | light, blooming |
| Anger | red | after level 2 | burns and melts | burning away obstacles, melting wax |
| Sadness | blue | after level 3 | dissolves and flows | water rises and flows |
| Hope | green | mixing | grows and connects | plants grow into bridges |
| Enthusiasm | orange | mixing | moves | lights windows, opens doors |
| Longing | violet | mixing | pulls and joins | stitches rips |

**Interactions:** on water, blue raises the level and red lowers it (the water evaporates); the pipette takes blue and also lowers the level. Plants grow towards the brightest light.

**Level template:** enter through a crack → 2–3 puzzles → closure (the whole level smoothly turns from grey to colour) → note in the margin → the emotion's colour unlocked permanently → crack to the next level. No death and no time limit.

## Level 1: *The Strange Garden* — joy (yellow) · tutorial

**Teaches:** the pipette, slots, mixing on the palette, and counting how much of what you need before you start. Permanent colours at the start: none. After the level: yellow permanently.

**Areas:** A — porch and garden in front of the wicket gate · B — orchard behind the gate · C — stream with a broken footbridge · D — bank under a high wall · E — dark gazebo · F — back of the garden with the girl. The wicket gate can always be opened from the inside, so the player can return to A.

**Colour sources:**

- **A:** lantern on the porch (yellow), marigolds by the porch (yellow), two apples (red × 2), two cornflowers (blue × 2).
- **B:** sunflower (yellow), rose (red), golden dragonfly (yellow; a guide waiting behind the gate, it can be caught when it lands low).
- **D:** blue butterfly (blue, flits between flowers, can be caught when it sits).

### Puzzle 1: The flowerbed from the rhyme (A)

- In front of the gate there is a row of five sketched flowers (positions 1–5 from the left). The gate opens when all five have the right colours.
- On the gate hangs the girl's torn drawing with a scribble: *"Yellows grow at the edges. Blue doesn't like a yellow neighbour."*
- **Solution:** yellow, red, blue, red, yellow. From the first hint: 1 and 5 are yellow. From the second: blue cannot be at 2 or 4, so it is at 3, and 2 and 4 are red.
- **Difficulty:** there are three slots and five flowers, so you have to paint while collecting. The second cornflower is a red herring.
- **Wrong arrangement** (checked once all 5 flowers have a colour): the flowers wilt, the colours go back to their sources and you can try again.

### Puzzle 2: Stream and wall (B → C → D)

**Obstacles**

- **Stream (C):** the footbridge is broken in two halves. Violet (red + blue, "pulls and joins") pulls the halves together and glues the footbridge.
- **Wall (D):** a high wall with a sketch of dry ivy on it. Green (yellow + blue, "grows") makes the ivy grow into a ladder.
- **Gazebo (E):** needs yellow (puzzle 3).

**Budget:** violet + green + yellow in the gazebo = red × 1, blue × 2, yellow × 2.

- Before the stream (in B) the player has: the rose (red), the sunflower (yellow) and the dragonfly (yellow). **There is no blue for violet**, and the butterfly is only on the other side of the stream.
- The only blue in reach sits in the flowerbed by the gate. The player can take **only one colour** from the flowerbed, because the flowerbed then wilts and the other colours return to their sources in A. They have to figure out that they need blue, i.e. the middle flower.
- A mistake does not block the game: the gate opens from the inside, so you can go back, arrange the flowerbed again and take the right colour.

**Solution**

1. In B, collect the sunflower and the dragonfly (2 × yellow) — or leave them for later, since there are only three slots.
2. Take blue from the middle flower of the flowerbed and red from the rose. Mix → violet. First mixing in the game: tutorial card.
3. Violet on the footbridge → crossing to D.
4. Catch the butterfly (blue), mix with yellow → green. Green on the ivy → climb the wall.
5. One yellow is left for the gazebo.

**Trap:** there are only three slots. Whoever collects everything at once (rose, sunflower, dragonfly, blue) cannot fit a fourth colour and has to mix the violet first to free a slot.

### Puzzle 3: The gazebo and the sun (D → E → F)

- The gazebo is a dark zone that cannot be crossed. The last yellow on the lantern inside → crossing to F.
- In F stands the girl, and a sketch of the sun hangs above the trees. There is no free yellow. You have to take the light from the gazebo lantern (the gazebo behind you goes dark) and give it to the sun.
- **Closure:** the sun shines → the garden takes on colour, the dragonfly flies in and lands on the girl's hand, a crack opens.

**Interactive objects**

| Object | Initial state | Accepts | Effect |
| --- | --- | --- | --- |
| Porch lantern | yellow | pipette | porch goes dark |
| Dragonfly | yellow, flying | pipette (when sitting) | falls asleep in the grass |
| Marigolds, apples (2), cornflowers (2), sunflower, rose | coloured | pipette | — |
| Butterfly | blue, flitting | pipette (when sitting) | turns grey and flies away |
| Flowerbed flowers (5) | sketch | yellow, red, blue, pipette | right arrangement opens the gate; taking a colour = flowerbed wilts |
| Broken footbridge | two halves | violet | the halves join |
| Ivy on the wall | sketch | green | grows into a ladder |
| Gazebo lantern | sketch | yellow, pipette | removes the dark zone |
| Sun | sketch | yellow | level closure |

**Story in the level**

- Note (on the back of the drawing from the gate): "The dragonfly is too big. Madame Céruse will say it's unrealistic."
- The Lady: through the house window you can see a studio in a castle and a figure walking to the easel (animated texture).

**Assets:** house with a porch, apple tree, cornflowers, sunflower, rose, 5-flower flowerbed (sketch, blooming, wilted), wicket gate and fence, torn drawing, stream with a footbridge (broken, glued), wall with ivy (sketch, ladder), gazebo, 2 lanterns, dragonfly (flight, landing, sleep), butterfly (flight, landing), girl, sun.

## Level 2: *Frenzy of Exultations* — anger (red)

**Teaches:** using the permanent yellow (light, scaring off the horse, cheaper mixes), choosing the right colour for an obstacle, planning routes with a limited amount of red and blue. Permanent colours at the start: yellow. After the level: red permanently.

**Mixing economy:** yellow is unlimited, so orange costs only red and green costs only blue. Violet costs red and blue at once, which makes it the most expensive. The player should learn this in this level.

**Areas:** A — low starting island with a stone lift · B — field of cracks with a gate locked by three seals · C — bridge over the void · C2 — edge with cold flames and a drifting island · D — plateau with the horse and a cliff.

**Colour sources:** 3 glowing stones (A), crack channels (B), the ember band on the path (C2) — red; 2 cold blue flames in stone bowls (C2) — blue.

### Puzzle 1: The lift and the darkness (A → B)

- The field of cracks lies high above the starting island. The only way up is a grey stone lift. Orange ("moves") sets it in motion.
- Three glowing stones (red) lie on the island. The player mixes with a permanent colour for the first time: yellow (unlimited) + red from a stone = orange. Only the stone is used up.
- The lift goes up. The orange stays in the mechanism, and the player now has only two stones (this matters in puzzle 2).
- It is dark at the top: only channels filled with red are visible, empty ones are invisible. The player lights the torches at the edge of the field with yellow to see the whole channel layout, including the channels that form the solution.

### Puzzle 2: The crack network (B)

**Rules**

- The field is a network of channels between nodes. A channel is either empty or filled with red. The pipette on a channel takes the red (channel empty); painting with red fills it.
- Embers flow only from source S, which cannot be taken, and only through filled channels connected to S. A red channel that is not connected to S glows but gives no heat.
- **Seals P1, P2, P3 melt only when the embers reach all three at once.** Then the gate opens permanently.
- **Node C sits right next to the bridge.** If the embers reach C, the bridge starts to burn. After 5 s the puzzle resets to its initial state (all reds back in place).
- **Red in the level:** 4 channels filled at the start + 2 stones left after the lift = 6. If the player wastes a stone, they can get it back: the pipette on the lift returns the orange and the lift goes back down.

Channels: S–A, S–B, A–P1, A–C, B–D, C–P2, C–D, D–P2, D–P3. At the start A–C, C–P2, C–D and D–P3 are filled.

**Trap:** the starting layout suggests the shortest route: just pour the stones into S–A and A–P1 and all seals get embers through C. But embers in C set the bridge on fire.

**Solution (6 channels):** S–A, A–P1, S–B, B–D, D–P2, D–P3.

1. Take the red from A–C, C–P2 and C–D (three slots full). Only D–P3 is left.
2. Fill B–D, D–P2 and A–P1 (nothing connects to S yet, so nothing heats).
3. Take the two stones and fill S–B and S–A. With the last channel the embers reach all three seals at once.

The order matters: if the player connects S–A before emptying A–C, the embers reach C immediately.

### Puzzle 3: Cold flames and the drifting island (C → C2 → D)

**Obstacles**

- **Ember band:** the path beyond the bridge is cut by a band of glowing rock (red). It cannot be crossed.
- **Chasm with an island:** a sketched island drifts above the chasm, far from the edge. A grey anchor stands on the edge. Violet ("pulls and joins") on the anchor pulls the island in and joins it to the edge.
- **Plateau wall:** a dry vine climbs up beyond the island. Green turns it into a ladder to plateau D.
- **Light:** the edge is lit only by two cold blue flames. Whoever takes them is left in the dark, where neither the anchor nor the vine is visible. Two sketched torches stand by the path.

**Budget:** violet (red + blue) + green (yellow + blue) = 1 red, 2 blues. There are exactly two blues in the level.

**Trap:** blue puts out red, so the most obvious move is to put out the ember band with a cold flame. That costs a blue that will then be missing for violet or green. (A mistake does not block the game: the pipette on the extinguished embers returns the blue and the embers come back.)

**Solution**

1. Take the red from the ember band with the pipette, just like from the cracks → the rock cools down and can be crossed. The player has red for violet without going back to the field of cracks.
2. Light both torches with (permanent) yellow so as not to be left in the dark.
3. Take both cold flames (2 × blue).
4. Red + blue = violet → on the anchor, the island floats in.
5. Yellow + blue = green → on the vine, climb up to the plateau.

**Order:** whoever takes the flames before lighting the torches ends up in the dark. The torches glow faintly, so they can be found and lit blindly, but lighting them first is more comfortable.

### Puzzle 4: The horse and the light (D, closure)

- On the plateau there is a separate source S2 and a loop of four glowing channels: S2–L2–L3–L4–S2. The loop lies in a deep ditch: the pipette cannot reach these channels. From node L3 an empty channel runs to the cliff edge K, within the player's reach. A sketched lantern stands at node L4.
- A black horse runs endlessly along the glowing channels. At a fork it always picks the familiar route. **It never runs into a node lit by a lantern** — it turns back before it.
- **Goal:** the horse has to run to K and stop there, and then it has to be calmed down with red.
- **Solution:**
  1. Light the lantern at L4 with yellow → the horse turns back before L4 and runs back and forth between S2 and L3.
  2. There is no free red on the plateau. The player has to realise that the gate is already permanently open, so they can go back to the field of cracks and take two reds from the channels.
  3. Fill L3–K → the horse runs S2–L2–L3–K and stops at the edge.
  4. Paint the horse with the second red.
- **Mistakes:** filling L3–K without the lantern does nothing, because at the L3 fork the horse picks the familiar loop. The lantern alone without L3–K traps the horse between S2 and L3.
- Cutscene: the horse calms down, the Lady's face is reflected in its eye, the player mounts it and rides over the cliff → the level gets its colour, a crack opens.

**Story in the level**

- Note (stuck into the rock on the starting island): "Ladies do not paint in anger."
- The Lady: the reflection of her face in the horse's eye in the calming cutscene.

**Assets:** rock islands, stone lift (down, up, moving), 3 glowing stones, crack channels (empty, with red, with embers), nodes, 3 seals and the gate, bridge (intact, burning), torches, ember band (glowing, cooled, extinguished), 2 cold flames in bowls, drifting island with an anchor, vine on the wall (sketch, ladder), ditch with the channel loop, lantern at L4, black horse (running along the path, turning back, stopping, cutscene with a rider), sparks and smoke.

## Level 3: *Ophelia* — sadness (blue) + mixing

**Teaches:** the order of moves, planning one blue budget over several puzzles, recovering mixes, and light as a tool for steering plants. Permanent colours at the start: yellow, red, so orange is free and unlimited. After the level: blue permanently.

**Areas:** three ponds connected by a river, stepping downwards. Pond A (start, raft, Ophelia) · pond B · pond C with a jetty · lily bridge at the jetty · bank E with the exit. The banks of all ponds are connected by a path, but the jetty can only be reached from the raft.

**Blue sources (only 3):** forget-me-nots on bank A, the tear on Ophelia's cheek (reachable from the raft in A), the kingfisher on a high branch above pond B (reachable only from the raft in B at water level 2). A yellow moon shines above the forest, and a sketched paper lantern floats on the water next to Ophelia.

### Puzzle 1: The sluices (A → B → C)

**Rules**

- Each pond has a water level of 0, 1 or 2. At the start: A = 2, B = 0, C = 1.
- The raft moves between neighbouring ponds (A–B, B–C) only at **equal level**.
- **Blue** on a pond: +1 level. **Pipette** on a pond: −1 and the blue returns to the slot (only if the pond was raised with blue). **Red** on a pond: −1, the water evaporates.
- The jetty at C can only be reached from the raft at level C = 2.

**Solution**

1. Collect blue from the forget-me-nots and from Ophelia's tear (2 blues).
2. Paint pond B twice → B = 2. Sail A → B.
3. From the raft in B, take the blue from the kingfisher.
4. Paint C → C = 2. Sail B → C and step out onto the jetty.
5. **Recover the blue:** from the bank, take two blues from B and one from C with the pipette. The player has 3 blues again.

**Trap:** the cleverer route (red lowers A to 1, one blue raises B to 1, cross B and C at level 1, the second blue raises C to 2) saves blue but skips the kingfisher. The player ends up with 2 blues instead of 3 and has to go back for the third at the lily bridge.

### Puzzle 2: The lily bridge (jetty → E)

- Five grey lilies lead from the jetty to bank E (positions 1–5). A lily painted with the right colour opens into a stable leaf that can be walked on.
- In the water under the lilies you can see coloured reflections: **red, blue, yellow, red, blue**. But in this river the reflection shows the **complementary colour**, not the real one.
- **How the player learns this:** right at the start they see that Ophelia's blue tear is reflected in the water as orange, and the red poppies in her hair as green. The third pair (yellow ↔ violet) follows by elimination. Note at the jetty: "In this river everything runs the other way round."
- **Solution:** green, orange, violet, green, orange.
- **Budget:** green is yellow + blue, violet is red + blue, orange is yellow + red. Exactly 3 blues are needed, i.e. all the ones recovered from the sluices. The player already knows all three mixes from levels 1 and 2; what's new is planning blue across two puzzles at once.
- **Wrong colour:** the lily closes and the colour returns to the slot.

### Puzzle 3: A branch to Ophelia (E, closure)

- From bank E you can see Ophelia floating far away on pond A, out of reach. A dry, sketched weeping willow stands on the bank.
- **New rule:** plants painted green grow towards the brightest light nearby. Right now the brightest light is the moon above the forest, so the willow would grow upwards, towards the trees.
- **Colour problem:** all three blues are in the lilies and there is no new blue. The player has to figure out that a mix can also be recovered: the pipette on a green lily returns the finished green (the lily behind closes, but the bridge is no longer needed).
- **Solution:**
  1. Take green from one of the green lilies.
  2. Take yellow from the moon with the pipette (the moon goes out; yellow is permanent, so this costs nothing).
  3. Light the paper lantern next to Ophelia with yellow.
  4. Green on the willow → the willow grows over the water towards the lantern, its branches reach Ophelia. The player walks along the bough.
- **Mistakes:** a willow painted while the moon is shining grows upwards. It can be undone with the pipette (take the green) and tried again.
- **Closure:** the player reaches Ophelia. Cutscene: she opens her eyes (Lucienne's face), stands up and walks onto the bank → the level gets its colour, a crack opens.

**Interactive objects**

| Object | Initial state | Accepts | Effect |
| --- | --- | --- | --- |
| Ponds A, B, C | levels 2, 0, 1 | blue, red, pipette | +1, −1, −1 with blue recovered |
| Raft | in pond A | — | moves at equal level |
| Forget-me-nots, tear, kingfisher | blue | pipette | 3 blue sources |
| Lilies (5) | grey | green, orange, violet, pipette | right colour opens a leaf; pipette returns the mix |
| Lily reflections | complementary colours | — | hint |
| Moon | yellow, lit | pipette, yellow | light above the forest |
| Paper lantern by Ophelia | sketch | yellow | light on the water |
| Weeping willow | sketch | green, pipette | grows towards the brightest light |

**Story in the level**

- Note (on the log by bank A): "No one may see me like this."
- The Lady: when the raft is in pond B, the water reflects the Lady instead of Lucienne. Later her silhouette passes between the trees on bank E.

**Assets:** three ponds with water levels, raft, jetty, forget-me-nots, kingfisher, Ophelia with poppies in her hair (lying, standing up), 5 lilies (closed, open), reflections in the water (complementary colours), moon, paper lantern on the water, weeping willow (sketch, grown over the water, grown upwards), log with a note.

## Finale: *The Starry Night* — all emotions

**Teaches:** everything at once, under pressure from the Lady. Permanent colours at the start: yellow, red, blue, but **right after entering, the Lady takes them away** (cutscene: she touches the palette, the colours turn grey). Each one has to be recovered from a source in the village; a recovered colour returns as permanent. Once the player has recovered all three, every mix is free. The difficulty then comes from the order, the Lady and her cat, not from the budget.

**Areas:** this is the king's commission, the canvas slashed in the prologue. One street from the well (left end) to the forge (right end), with three houses and a square with a lantern along it. Behind the village, a cypress and a hill under a sky with three vortices and a rip. The Lady patrols the street and the square.

**The Lady's cat:** a black cat with green eyes sits on the low wall by the square and watches the lantern. As long as the cat sees the player painting, the Lady knows where the player is and goes there at once. The cat's eyes are the only green in the village.

### Puzzle 1: Recovering the colours

1. **Blue:** the water in the well, off the Lady's route and out of the cat's sight. The first colour can always be obtained safely.
2. **The cat:** sneak up on the cat from behind and take the green from its eyes with the pipette. The cat turns grey and falls asleep, and the Lady loses its eyes: from now on she only patrols. The player has their first mix in a slot (useful in puzzle 2).
3. **Yellow:** the lantern on the square, which the Lady passes every few moments. Blue on the old cart by the forge, at the other end of the street, as a lure → the Lady goes to paint over it, and the player takes the yellow from the lantern. The square goes dark.
4. **Red:** the embers in the forge hearth behind a shutter overgrown with sketched ivy. Yellow makes the ivy bloom and uncover the window → pipette through the window. The forge goes dark.

**Trap:** whoever tries to take the yellow from the lantern while the cat is still watching is spotted immediately, even if they lured the Lady away earlier. The player has to realise that the cat's eyes are also a colour that can be taken.

### Puzzle 2: The three windows from the rhyme

- Three houses along the street: left, middle, right. They belong to the baker, the shoemaker and the blacksmith, but the signs are sketches without text. The doors open when the window glows with the right colour. A shortcut to the cypress leads through the three houses, away from the Lady's route.
- A note with a rhyme hangs on a board by the well:
  - *"The baker dwells by the corner well,"*
  - *"the smith by his fire, as the embers tell."*
  - *"Violet glows by the baker's side,"*
  - *"but green near the fire will never abide."*
- **Solution:** the baker is the left house, the blacksmith the right, the shoemaker in the middle. **Left: green, middle: violet, right: orange.**
- **Wrong colour:** the window goes dark, the colour returns to the slot, and the Lady hears the shutter bang and goes there.
- **Pressure:** the houses are on the Lady's route. The dark square (after taking the yellow from the lantern) is the only place where the Lady does not notice painting, so the decisions from puzzle 1 make this puzzle easier.

### Puzzle 3: The cypress and the light

- A sketched cypress painted green grows towards the brightest light (the player knows this rule from level 3).
- Candidates: the lantern on the square, the fire in the forge, the lit house windows (the blacksmith's orange window is the closest) and the sketch of the moon above the hill.
- **Solution:** light the moon with yellow and make sure nothing below shines brighter. The lantern and the forge are already out after puzzle 1, but the blacksmith's window has to be put out for a moment (take the orange). The door has already been opened, so this is fine.
- A cypress that grew the wrong way can be undone with the pipette and tried again.

### Puzzle 4: The vortices and the rip (the hill)

- Three vortices hang in a row in the sky: V1, V2, V3. The rip runs beneath them. Each vortex has a grey anchor that points in one of four directions. The hill is dark: to see the anchors, the stars have to be lit with yellow.
- **Orange** ("moves") rotates a vortex by 90° clockwise. The vortices mesh like gears: rotating one rotates its neighbours by 90° the other way.
- **Violet** on an anchor stitches the rip, but only when the anchor points down, at the rip. When all three are stitched, the sky is whole.
- **Initial state:** V1 points up, V2 right, V3 left. Goal: all three down.

| Move | V1 | V2 | V3 |
| --- | --- | --- | --- |
| Orange on V1 | +90° | −90° | — |
| Orange on V2 | −90° | +90° | −90° |
| Orange on V3 | — | −90° | +90° |

- **Solution:** orange on V2 twice, on V3 once. After two rotations of V2: V1 down, V2 left, V3 right. After rotating V3: V2 down, V3 down. Then violet on the three anchors.
- **Trap:** the most obvious move is to turn V1 straight down (orange on V1 twice), but that throws V2 off. The solution needs V1 to turn "along the way".
- Violet in a stitched anchor locks its vortex, so stitching one anchor too early makes rotating the others harder. The pipette on an anchor returns the violet and unlocks the vortex.

**The last brushstroke:** once the sky is stitched, a sketch of a small figure looking at the sky appears on the hill. Painting it with any colour → the dragonfly lands next to it, the screen fades to white → epilogue.

**Interactive objects**

| Object | Initial state | Accepts | Effect |
| --- | --- | --- | --- |
| Well | blue water | pipette | blue recovered |
| The Lady's cat | green eyes, awake | pipette (from behind) | falls asleep, the Lady stops tracking; gives green |
| Cart and other grey objects | grey | primary colour | lure for the Lady |
| Lantern on the square | yellow, lit | pipette, yellow | light on the square |
| Ivy on the forge shutter | sketch | yellow | uncovers the window |
| Forge hearth | red | pipette | red recovered |
| House windows (3) | grey | green, violet, orange, pipette | right colour opens the door |
| Moon | sketch | yellow | light above the hill |
| Cypress | sketch | green, pipette | grows towards the brightest light |
| Stars | sketch | yellow | light the hill and the anchors |
| Vortices (3) | grey, rotating | orange | 90° rotation, neighbours the other way |
| Vortex anchors (3) | grey | violet, pipette | stitches the rip when pointing down |
| Figure sketch on the hill | sketch | any colour | end of the game |

**Story in the level:** no note. The Lady is physically present here, on patrol, and her cat is the first time the player takes a colour directly from the Lady.

**Assets:** street with three houses (windows, doors, sketched signs), well, square with a lantern, low wall with the cat (awake, sleeping), forge with a shutter and a hearth, cart (lure), board with a note by the well, cypress (sketch, grown upwards, grown sideways), hill, stars, moon, sky with a rip, 3 vortices with anchors (rotating in 90° steps), the Lady (gliding), small figure sketch.

## The Lady: state machine

For the MVP, two states are enough, Patrol and Painting over, plus catching the player. Tracking is added if there is time.

- **She sees only primary colours** (yellow, red, blue). She ignores grey objects and mixed colours.
- **Painting over:** grey spreads from the point of contact (shader with a noise mask), the object returns to the Grey state and loses its effect.
- **Several colours in range:** she goes to the nearest.
- **Catching:** no death. The player returns to the last checkpoint, and the last object painted with a primary colour turns grey.
- **Movement:** the Lady glides above the ground like a figure lifted out of a painting, with no leg animation.

**Starting parameters (to be tuned)**

| Parameter | Value |
| --- | --- |
| Sight range | 8 m, 120° cone, needs line of sight |
| Patrol speed | 1.5 m/s |
| Speed when heading to a colour | 2.5 m/s |
| Time to paint over an object | 2 s |
| Catch range | 1 m |
| Patrol route points | 6–8 points in the village streets (`LADY_PATROL_1…n`) |

## Art: how the models are prepared

Notes on what we hand over to the programmers and in what form.

### Agreed with the programmers

- [x] **Grey and coloured look.** Decided by node properties, not materials: every `paintable` object is drawn desaturated (or as a sketch) until painted. `paint_mode: reveal` objects (one right colour) then show their own texture in full colour; `paint_mode: tint` objects (several possible colours) show the greyscale of their texture multiplied by the painted colour. `accepts` lists the colours an object reacts to. See `AGENTS.md` → *Painting*.
- [ ] **Sketch look.** A separate pencil-line texture (easier for the programmers) or a shader effect.
- [ ] **Format.** glTF 2.0 (.glb) for everything.
- [ ] **Marker names** in the level blockouts (list below).
- [ ] **Triangle budget** per character and per level.

### Export rules (every model)

- Scale: 1 unit = 1 metre. Before export, Ctrl+A → All Transforms.
- Origin where the object rotates or stands: vortices in the centre, gate on the hinge, plant at the base, character between the feet.
- Normals facing outwards (Overlays → Face Orientation, all blue), no holes, Shade Flat.
- Textures: a colour atlas (a small image with colour squares, UVs placed on the squares) or a custom texture, max 1024×1024.
- Names: `L1_lantern`, `L2_horse`, `F_vortex_1`. Paintability, accepted colours and the painted look are node properties (`paintable`, `accepts`, `paint_mode`), not materials.
- Object states (sketch, blooming, wilted…) as separate models with the suffix `_sketch`, `_blooming`, `_wilted`, or as an animation.

### Level blockouts

Each level is one Blender scene exported to .glb. Special places are marked with empty objects:

| Name | Meaning |
| --- | --- |
| `SPAWN` | player start |
| `CHECKPOINT_1`, `_2`… | return points after being caught |
| `LADY_PATROL_1`…`n` | consecutive points of the Lady's route |
| `TRIGGER_name` | zone where something happens (cutscene, note) |
| `COL_name` | invisible, simplified collision mesh |
| `CAMERA_name` | camera setup for a cutscene (optional) |
| `LIGHT_name` | light marker (`light`, `color`, `start_state` properties) |

### Work order

1. Test piece: Lucienne with a walk cycle, a lantern (one colour), a flowerbed flower (`paint_mode: tint`), a small blockout of level 1 puzzle 1 with markers. Hand it over to the programmers and check that it works.
2. Adjust the rules after the test.
3. Level 1 complete → level 2 → level 3 → finale.
4. UI and prologue cards in parallel, while the models wait for the programmers.

### Characters

- [x] **Lucienne:** standing, walk, run, aiming the pipette, taking a colour, painting, getting caught
- [x] **The Lady:** gliding, painting-over gesture, the palette-taking cutscene (finale)
- [x] **The Lady's cat:** awake, sleeping (two models, no rig)

### Asset list: level 1 (The Strange Garden)

- [x] house with a porch, wicket gate and fence, torn drawing
- [x] apple tree, cornflowers, marigolds, sunflower, rose
- [x] 5-flower flowerbed: sketch, blooming, wilted (`paint_mode: tint`)
- [x] stream with a footbridge: broken, glued
- [x] wall with ivy: sketch, ladder
- [x] gazebo, 2 lanterns, sun
- [x] dragonfly: flight, landing, sleep
- [x] butterfly: flight, landing
- [x] girl

### Asset list: level 2 (Frenzy of Exultations)

- [x] rock islands
- [x] stone lift: down, up, moving
- [x] 3 glowing stones
- [x] crack channels: empty, with red, with embers; nodes
- [x] 3 seals and the gate
- [x] bridge: intact, burning
- [x] torches
- [x] ember band: glowing, cooled, extinguished
- [x] 2 cold flames in bowls
- [x] drifting island with an anchor
- [x] vine on the wall: sketch, ladder
- [x] ditch with the channel loop, lantern
- [x] black horse: run, turn back, stop, cutscene with a rider
- [ ] sparks and smoke (effects, in the engine)

### Asset list: level 3 (Ophelia)

- [x] three ponds with water levels, sluices
- [x] raft, jetty, log with a note
- [x] forget-me-nots, kingfisher
- [x] Ophelia with poppies in her hair: lying, standing up
- [x] 5 lilies: closed, open (`paint_mode: tint`)
- [x] reflections in the water (complementary colours)
- [x] moon, paper lantern on the water
- [x] weeping willow: sketch, grown over the water, grown upwards

### Asset list: finale (The Starry Night)

- [x] street with three houses: windows (`paint_mode: tint`), doors, sketched signs
- [x] well, square with a lantern, cart (lure)
- [x] low wall with the cat
- [x] forge with a shutter (ivy: sketch, bloomed) and a hearth
- [x] board with a note (rhyme) by the well
- [x] cypress: sketch, grown upwards, grown sideways
- [x] hill, stars, moon
- [x] sky with a rip, 3 vortices with anchors (origin at the vortex centre)
- [x] small figure sketch on the hill

### UI and the rest

- [x] palette with 3 slots and permanent colours, mixing tray, pipette (empty, with colour), colour icons
- [x] highlight for an object in reach (outline or glow)
- [x] "the Lady sees you" indicator
- [x] font, main menu, pause
- [ ] story cards (1920×1080): prologue and epilogue
- [x] sky / background for each level (skybox); black fog for dark zones in the engine

## Team decisions

- [x] **Palette controls:** see "Palette UI" in Shared systems.
- [x] **Camera:** behind Lucienne, with collision: next to a wall or obstacle it moves closer to the character so it doesn't clip into geometry.
- [x] **Targeting:** the nearest interactive object in Lucienne's reach (in the direction she is facing) is highlighted. The pipette and painting act on the highlighted object.
- [x] **Dark zones (levels 1 and 2):** an invisible collision mesh stands at the edge of the darkness (`COL_darkness_name`) and disappears once the zone is lit with yellow. The darkness shows as black fog, and Lucienne stops at the edge and says a short line (e.g. "I can't see anything here").
- [x] **Cutscenes (horse, Ophelia, finale):** cutscenes inside levels are engine animations (horse with a rider, Ophelia standing up, the Lady taking the palette, the last brushstroke). Story cards are used only in the prologue and epilogue.
- [x] **Checkpoints in the finale:** one checkpoint at the cypress. Getting caught earlier sends the player back to the start of the finale, but recovered colours and opened houses stay.
