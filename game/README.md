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
- From wave 2, a monster occasionally spits at you (about every 10 to 14 seconds, with 2 to 3 seconds of warning): lean, duck or shield before it lands. That part is for the webcam (MediaPipe pose).

| Wave | New shape |
|---|---|
| 1 | horizontal, vertical, slash, backslash |
| 2 | vee |
| 3 | caret, circle |
| 4 | zigzag |

## Controls

| Input | Does |
|---|---|
| Mouse / finger drag | draw a glyph |
| 1 to 8 | cast a glyph directly |
| A / D / S / F | lean left, lean right, duck, shield |
| Space or click | start / restart |
| M | mute |
| G | toggle the background colour grade |

## Hooks for hardware

| Hook | Used by |
|---|---|
| `js/mqtt.js` subscribes to `wand/spell` over WebSockets (port 9001) | the wand and `ml/classify_live.py` |
| `window.spellcaster.cast(gesture, conf, src, latencyMs)` | anything else that classifies |
| `window.spellcaster.pose('left' / 'right' / 'duck' / 'shield' / null)` | the webcam pose code |
| `window.castGesture(name)` | quick tests from the browser console |
| `index.html?ws=ws://HOST:PORT` | a plain WebSocket sending `"circle"` or `{"gesture":"circle"}` |
| `index.html?mqtt=ws://HOST:9001` | a broker that isn't on this laptop |

Spells with confidence under 0.6 show **?** instead of casting.

The mouse recognizer resamples each stroke to 32 points, scales it by its longer side, and compares it with templates of all 8 shapes in both directions (circles from 8 starting points, several widths for vee, caret, zigzag and circle). Tested on 1,600 wobbly strokes (200 per shape): 100% correct.
