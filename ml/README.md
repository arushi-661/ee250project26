# Spellcaster ML toolkit

Turns wand motion into spells: record casts, train a random forest, then classify live and send spells to the game.

## 1. One-time setup

Open a terminal in the `ml/` folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
brew install mosquitto
```

**Why a virtual environment (`.venv`)?** It keeps this project's packages (numpy, scikit-learn, paho-mqtt) in their own folder, so they can't clash with other Python projects on your laptop. Always run the scripts with `.venv/bin/python` (or run `source .venv/bin/activate` once per terminal, then plain `python` works).

## 2. Start the MQTT broker

From the `spellcaster/` folder (one level up from `ml/`):

```bash
/opt/homebrew/sbin/mosquitto -c mosquitto.conf -v
```

Leave that terminal open. `-v` prints every connection, which is handy for checking that the wand connected.

**Why our own `mosquitto.conf`?** By default Mosquitto only accepts connections from the laptop itself, so the ESP32 couldn't connect. Our config listens on the whole network on port 1883 (ESP32 and Python) and port 9001 (WebSockets, for the browser game).

The wand needs the laptop's IP address. Find it with:

```bash
ipconfig getifaddr en0
```

If the wand can't connect, check that both are on the same Wi-Fi and that macOS isn't blocking Mosquitto (System Settings > Network > Firewall).

## 3. Order of operations

| Step | Command | What you get |
|---|---|---|
| Check the wand is streaming | `mosquitto_sub -t 'wand/#' -v` | IMU batches scrolling, trigger messages when you squeeze |
| Record | `.venv/bin/python record.py` | `data/raw/<person>/<gesture>_<n>.csv` |
| Train | `.venv/bin/python train_rf.py` | accuracy numbers, `models/rf.joblib`, `eval/rf_results.json` |
| Play (laptop classifies) | `.venv/bin/python classify_live.py` | spells published to `wand/spell` for the game |
| Put the model on the wand | `.venv/bin/python export_model.py` | `firmware/wand/src/model.h`, checked against Python |
| Compare with a CNN | `.venv/bin/python train_cnn.py` | CNN accuracy next to the forest's |

### Recording tips

- The 8 shapes are the same as in the game: horizontal, vertical, slash `/`, backslash `\`, vee `V`, caret `^`, circle, zigzag `Z`. Draw them in the air facing the screen, about half a metre across. Either direction counts, so record **both directions** (half each).
- Aim for **20 casts of each of the 9 labels per person** (8 shapes plus junk). Two people means you can run leave-one-person-out testing, which is the honest accuracy number.
- **Vary your casts** a little: faster, slower, bigger, smaller. The model only learns what it has seen.
- **Junk** = squeeze the grip while doing non-spell things (picking the wand up, scratching your head, pointing at the screen, half a gesture). This teaches the model to cast nothing on an accidental squeeze.
- Messed up a cast? **Quickly tap the grip** (under 0.15 s) and the last saved cast is deleted.
- Grip not working yet? `record.py --no-grip` lets you press Enter and then cast within 1.5 seconds.

### Reading the training output

1. **Random 5-fold accuracy**: easy test, usually high.
2. **Leave-one-person-out**: trained on everyone except one person, tested on them. This is the number to put in the write-up.
3. **Threshold table**: for each confidence cutoff, how many real spells cast correctly, how many cast the wrong spell, and how many junk movements cast by accident. The script picks the cutoff that best balances these (wrong spells and accidental casts count double, because they feel worse to the player than a miss). It never picks below 0.4 (`MIN_THRESHOLD` in `config.py`).
4. **Confusion matrix**: which gestures get mixed up. If two are often confused, record more of both or make the gestures more different.

### What the features are, and a result worth reporting

Each cast becomes 91 numbers (`features.py` explains each one). The first version had only 71: per-axis summaries like average, spread, peaks and FFT bands. On fake data that version scored **72.5%** leave-one-person-out, mixing up **slash with backslash** and **vee with caret**.

- Slash and backslash have the same per-axis numbers. They only differ in whether moving right happens together with moving up or down, so we added the **correlation** between the up/down and left/right axes.
- Vee (down then up) and caret (up then down) differ only in order, which per-axis summaries throw away, so we added each axis's **average over the first, middle and last third**.

With those 20 extra numbers it scored **95.6%**, and the new correlation feature became the single most useful one. Re-check this with real recordings, because fake data is cleaner than real hands.

### Augmentation

```bash
.venv/bin/python train_rf.py --augment 5
```

Adds 5 slightly changed copies of every training cast: tilted up to 15 degrees, 0.8x to 1.2x speed, 0.9x to 1.1x strength, plus a little noise. Only training casts get copies, never test casts, so the accuracy number stays honest. Run with and without `--augment` and compare the leave-one-person-out numbers: that comparison is a good result for the write-up.

### On-device classification

`export_model.py` writes the forest as C code (`model.h`), compiles it on the laptop, and checks its probabilities match scikit-learn's exactly before you upload. `tools/check_features_c.py` does the same check for the C feature code (`features.h`). If you change `features.py`, change `features.h` the same way and rerun that check.

We wrote our own exporter instead of using micromlgen because micromlgen only gives the winning gesture, and we need a confidence number for the threshold.

### CNN comparison

```bash
.venv/bin/pip install -r requirements-cnn.txt
.venv/bin/python train_cnn.py
```

A small 1D CNN (about 12,000 weights) that learns from the raw 64-step signal instead of our 91 hand-picked features, tested exactly the same way as the forest. Run `train_rf.py` on the same data first and it prints the two side by side. With only a few hundred casts the forest often wins, which is a fine result to report.

## 4. Testing without the wand

```bash
.venv/bin/python tools/fake_data.py
.venv/bin/python train_rf.py --data ../data/fake
```

This makes 280 fake casts and trains on them. Expect around 100%, because fake gestures are much cleaner than real ones. **Never mix `data/fake` into real training data.**

To test the live parts, run the broker, then in two more terminals:

```bash
.venv/bin/python classify_live.py
```

```bash
.venv/bin/python tools/fake_wand.py
```

Type a gesture name (like `left`) into the fake wand and the classifier should print `SPELL left`. `record.py` works with the fake wand too.

To see spells land in the game, serve the game folder and open it (browsers block some features on `file://` pages):

```bash
cd ../game && python3 -m http.server 8765
```

Open http://localhost:8765, press Space, and check the top right says **wand connected**. Type the glyph shown over a monster into the fake wand (like `slash`) and watch it hit. The line above the legend shows what arrived, its confidence and the delay.

## 5. Wand MQTT format (for the firmware)

The Python side expects exactly this. `tools/fake_wand.py` is a working reference that sends the same messages.

**`wand/imu`** (wand to laptop), 100 readings per second, sent in batches of 10:

```json
{"s": [[t_ms, ax, ay, az, gx, gy, gz], ... 10 rows ...]}
```

- `t_ms`: milliseconds from the wand's NTP-synced clock (Unix time in ms, so use a 64-bit integer)
- `ax ay az`: acceleration in **g** (MPU6050 at ±4 g: raw / 8192)
- `gx gy gz`: rotation in **degrees per second** (MPU6050 at ±500 °/s: raw / 65.5)

**`wand/trigger`** (wand to laptop), sent when the grip is pressed and released:

```json
{"t": t_ms, "down": 1}
{"t": t_ms, "down": 0}
```

`t` must come from the same clock as the IMU timestamps. A plain `1` / `0` payload also works, but then the laptop guesses the time, which is less precise.

**Why timestamps from the wand?** The laptop cuts a cast by keeping readings between "down" and "up". Wi-Fi delivers messages a bit late and unevenly, so using arrival time would chop off the start or end of casts. The wand's own clock doesn't have that problem.

**`wand/mode`** (laptop to wand): `record`, `play` or `laptop`. `record.py` sends `record` while recording. `classify_live.py` sends `laptop` so the wand stops classifying by itself (otherwise every spell would be cast twice). Both send `play` when they quit, which hands classifying back to the wand.

**`wand/spell`** (classifier to game):

```json
{"t": 1796421463039, "gesture": "left", "conf": 0.9, "src": "laptop"}
```

The wand sends the same thing with `"src": "wand"` plus `"infer_us"`, the time the ESP32 took to classify in microseconds.

## Results on the real wand (Dec 4, 2026)

176 casts from one person (20 of each shape and junk; 4 bad recordings set aside in `data/rejected/`, see its README). Trained with `python train_rf.py --augment 5 --reverse`.

| | Accuracy |
|---|---|
| Random 5-fold, no augmentation | 92.6% |
| Random 5-fold, `--augment 5` | 92.6% (but 91.0% correct at the safety cutoff vs 84.0% without) |
| Held-out spells played **backwards**, without `--reverse` | 39.1% |
| Held-out spells played backwards, with `--reverse` | 95.5% |
| Random 5-fold, `--augment 5 --reverse` (the model on the wand) | 90.9% |
| At the chosen cutoff (0.55) | 89.7% correct, 1.3% wrong spell, 15% of junk moves cast something |

- **The slash-read-as-V problem is gone.** The old geometric classifier only used 2 gyro axes, which didn't match how the IMU is mounted. The forest uses all 6 axes and learned the mounting from the data.
- **Backwards casts (`--reverse`).** The lines were only recorded in one direction, but the game accepts both. Drawing backwards is the same motion played in reverse: reverse the readings and flip the sign of the gyro, but **not** the accel (acceleration is a second derivative, so reversing time twice cancels; gravity also stays down). Without this, backwards spells were 39% right; with it, 95.5%, costing under 2 points on forward casts. This is tested on simulated backwards casts; a few real backwards recordings would confirm it.
- **Junk is the weak spot** (only 20 recordings). More junk and a second person's recordings would help most, and a second person gives the leave-one-person-out number.

## Files

| File | What it does |
|---|---|
| `config.py` | All shared settings (topics, gestures, model size, paths). Change things here. |
| `features.py` | Turns one cast into 91 numbers. Run it on a CSV to see them. |
| `wand_listener.py` | MQTT listener that cuts the stream into casts. Used by record and classify. |
| `record.py` | Records training casts. |
| `train_rf.py` | Trains and evaluates the random forest. |
| `classify_live.py` | Live laptop classifier (the backup if on-device doesn't work). |
| `augment.py` | Makes varied copies of casts for training. |
| `export_model.py` | Writes the forest to `firmware/wand/src/model.h` and checks it. |
| `train_cnn.py` | 1D CNN, evaluated the same way as the forest. |
| `tools/` | Fake data, fake wand, and the C-vs-Python feature check. |
