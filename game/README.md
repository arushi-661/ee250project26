# Spellcaster (the game)

A single-file canvas game: a hooded warlock at the bottom of a cursed graveyard, monsters flying in from the sides and the sky. Based on the original glyph-drawing game design, with a monster theme.

## Run it

```bash
cd game && python3 -m http.server 8765
```

Open http://localhost:8765. Opening `index.html` directly also works for mouse and keyboard play.

## How to play

- Each monster carries a chain of 1 to 3 glyphs (the boss on every 5th wave has 5).
- Draw the **first** glyph in a chain to strike the **nearest** monster that needs it. Clear the whole chain to destroy it.
- A real shape that no monster needs **fizzles** and resets your combo. A scribble the game can't read shows **?** with no penalty.
- Combo multiplier = 1 + combo / 4 (rounded down). 10 points × multiplier per glyph, 25 × multiplier per kill. From combo 3, a gold chain beam links your last two hits.
- A monster that reaches you costs a heart (5 total). Every second wave gives one back.
- From wave 2, things start coming at you that you dodge with your body (about every 9 to 12 seconds, a bit more often in later waves). Each one sounds an alarm, pulses the screen edges red and shows a **DODGE** card at the top: what is coming, a little figure doing the move, what to do, and a countdown. An arrow at the warlock's feet points where to go, and the card turns green once you're in the right pose. The first one gives you 4.5 seconds, later ones about 3. The other monsters slow down while you dodge.

| Hazard | From wave | What you see | Dodge |
|---|---|---|---|
| Spit | 2 | dashed aim line from a monster, then a glob | any of the 4 moves (the card says which) |
| Meteor | 2 | red target on the ground on one side of you, then a falling rock | lean the **other** way |
| Scythe | 3 | red band at head height, then a spinning blade sweeps through | duck |
| Shockwave | 3 | the ground glows red, then a crest of energy rolls in | jump (any time in the last ~45%) |
| Ember rain | 4 | sparks start falling, then pour down | shield, and **keep it up** until it stops (a slip under 0.35 s is forgiven) |

From wave 4 (more often on boss waves), sometimes two hazards come back to back, 0.7 s apart.
- Press **T** any time to practice a random hazard (handy for learning the moves or checking the camera).

| Wave | New shape |
|---|---|
| 1 | horizontal, vertical, slash, backslash |
| 2 | vee |
| 3 | caret, circle |
| 4 | zigzag |

## Physical moves

The drawn shapes are the big spells; these keep your body moving in between.

| Move | Wand (button NOT held) | Webcam | Key | Does |
|---|---|---|---|---|
| **Bolt** | thrust / stab forward | | B | knocks the nearest monster back (+2). Doesn't break glyphs, so it buys time. 0.8 s cooldown |
| **Shield** | point the wand straight up | raise one hand | F | blocks spit and ember rain while held |
| **Nova** | shake the wand hard | raise **both** arms | N | only when charged: destroys every monster on screen (the boss loses 2 glyphs) and cancels the current hazard |
| **Jump** | | jump (shoulders rise 15% of your torso length) | W / Up | clears shockwaves |
| **Lean** | | lean left / right | A / D | the warlock slides 110 px |

**The Nova is earned:** every successful cast adds one pip to the NOVA meter (top left). After 8 it glows and says how to unleash it. Firing it with no monsters on screen keeps the charge.

**How the wand moves are detected** (`js/wandmoves.js`, no machine learning, just physics on the `wand/imu` stream the wand always sends):
- **thrust:** acceleration jumps more than 1.6 g above this sensor's own gravity reading (ours reads 1.10 g at rest, so the code learns it instead of assuming 1 g) with under 220 deg/s of rotation. A swing rotates a lot; a stab doesn't.
- **shake:** the strongest rotation axis flips direction 4 times within 0.9 s at over 200 deg/s.
- **point up:** the smoothed gravity direction tilts more than 55 deg from where the wand rests, for at least 0.25 s. Lowering it below 40 deg drops the shield.
- While the button is held, none of these fire: that motion is a shape for the model.

The numbers are at the top of `js/wandmoves.js`. `wandMoves.debug = true` in the console prints each detection. `spellcaster.stats()` now also counts bolts, novas and wand shields.

## Music

`audio/boss_battle.m4a` loops while you play (30% volume, 60% on boss waves) and stops at game over. It was converted from a 32 MB WAV with `afconvert -f m4af -d aac -b 128000 "boss battle.wav" audio/boss_battle.m4a` (about 3 MB). The volumes are `MUSIC_VOL` and `MUSIC_BOSS_VOL` in `index.html`.

## Webcam dodging

Open the game in **Chrome** at http://localhost:8765 (the camera only works on `localhost` or https, not a `file://` page) and press **C**.

1. A small camera panel appears in the bottom right. Stand where your head and shoulders are in view and **stay still for 3 seconds** while it calibrates.
2. Then move. The panel shows the pose it sees, with dashed lines marking how far you need to move:

| Pose | Rule |
|---|---|
| Lean left / right | middle of your shoulders moves sideways more than **half a shoulder width** |
| Duck | middle of your shoulders drops more than **20% of your torso length** (shoulders to hips; if your hips are out of frame it uses 1.6 shoulder widths instead) |
| Shield | either wrist goes **above your nose** |

A pose only counts after 3 frames in a row, so one glitchy frame can't dodge for you. Press **C** again to recalibrate (do it if you move your chair or the laptop), **Esc** to turn the camera off. Keyboard dodging keeps working the whole time.

The numbers live at the top of `js/pose.js` (`LEAN`, `DUCK`, `HOLD`) if dodges feel too easy or too hard.

**For the write-up:** every successful dodge shows your reaction time (from the warning appearing to being in the right pose). In the browser console, `spellcaster.stats()` gives this game's dodges, hits, success rate, all reaction times and the median. The camera panel also shows frames per second and how long the pose model takes per frame.

## Controls

| Input | Does |
|---|---|
| Mouse / finger drag | draw a glyph |
| 1 to 8 | cast a glyph directly |
| A / D / S / F / W | lean left, lean right, duck, shield, jump |
| B / N | bolt / Nova (same as thrusting / shaking the wand) |
| C | webcam dodging on / recalibrate (Esc turns it off) |
| T | practice a dodge right now |
| Space or click | start / restart |
| M | mute (sound effects and music) |
| G | toggle the background colour grade |

## Hooks for hardware

| Hook | Used by |
|---|---|
| `js/mqtt.js` subscribes to `wand/spell` over WebSockets (port 9001) | the wand and `ml/classify_live.py` |
| `window.spellcaster.cast(gesture, conf, src, latencyMs)` | anything else that classifies |
| `window.spellcaster.pose('left' / 'right' / 'duck' / 'shield' / null)` | the webcam pose code (`js/pose.js`) |
| `window.spellcaster.stats()` | dodge success rate and reaction times |
| `window.spellcaster.practiceDodge('meteor')` | trigger one hazard (`spit`, `meteor`, `scythe`, `barrage`) |
| `window.castGesture(name)` | quick tests from the browser console |
| `index.html?ws=ws://HOST:PORT` | a plain WebSocket sending `"circle"` or `{"gesture":"circle"}` |
| `index.html?mqtt=ws://HOST:9001` | a broker that isn't on this laptop |

Spells with confidence under 0.6 show **?** instead of casting.

The mouse recognizer resamples each stroke to 32 points, scales it by its longer side, and compares it with templates of all 8 shapes in both directions (circles from 8 starting points, several widths for vee, caret, zigzag and circle). Tested on 1,600 wobbly strokes (200 per shape): 100% correct.
