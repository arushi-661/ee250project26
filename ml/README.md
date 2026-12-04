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
| Play | `.venv/bin/python classify_live.py` | spells published to `wand/spell` for the game |

### Recording tips

- Aim for **20 casts of each of the 7 labels per person** (6 gestures plus junk). Two people means you can run leave-one-person-out testing, which is the honest accuracy number.
- **Vary your casts** a little: faster, slower, bigger, smaller. The model only learns what it has seen.
- **Junk** = squeeze the grip while doing non-spell things (picking the wand up, scratching your head, pointing at the screen, half a gesture). This teaches the model to cast nothing on an accidental squeeze.
- Messed up a cast? **Quickly tap the grip** (under 0.15 s) and the last saved cast is deleted.
- Grip not working yet? `record.py --no-grip` lets you press Enter and then cast within 1.5 seconds.

### Reading the training output

1. **Random 5-fold accuracy**: easy test, usually high.
2. **Leave-one-person-out**: trained on everyone except one person, tested on them. This is the number to put in the write-up.
3. **Threshold table**: for each confidence cutoff, how many real spells cast correctly, how many cast the wrong spell, and how many junk movements cast by accident. The script picks the cutoff that best balances these (wrong spells and accidental casts count double, because they feel worse to the player than a miss). It never picks below 0.4 (`MIN_THRESHOLD` in `config.py`).
4. **Confusion matrix**: which gestures get mixed up. If two are often confused, record more of both or make the gestures more different.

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

## 5. Wand MQTT format (for the firmware)

The Python side expects exactly this. `tools/fake_wand.py` is a working reference that sends the same messages.

**`wand/imu`** (wand to laptop), 100 readings per second, sent in batches of 10:

```json
{"s": [[t_ms, ax, ay, az, gx, gy, gz], ... 10 rows ...]}
```

- `t_ms`: milliseconds from the wand's NTP-synced clock (Unix time in ms, so use a 64-bit integer)
- `ax ay az`: acceleration in **g** (MPU6050 at ±2 g: raw / 16384)
- `gx gy gz`: rotation in **degrees per second** (MPU6050 at ±250 °/s: raw / 131)

**`wand/trigger`** (wand to laptop), sent when the grip is pressed and released:

```json
{"t": t_ms, "down": 1}
{"t": t_ms, "down": 0}
```

`t` must come from the same clock as the IMU timestamps. A plain `1` / `0` payload also works, but then the laptop guesses the time, which is less precise.

**Why timestamps from the wand?** The laptop cuts a cast by keeping readings between "down" and "up". Wi-Fi delivers messages a bit late and unevenly, so using arrival time would chop off the start or end of casts. The wand's own clock doesn't have that problem.

**`wand/mode`** (laptop to wand): `record` or `play`. `record.py` sends `record` at start and `play` when it quits. In `play` mode the wand can classify on its own later (Saturday's on-device step).

**`wand/spell`** (classifier to game):

```json
{"t": 1796421463039, "gesture": "left", "conf": 0.9, "src": "laptop"}
```

The on-device classifier should send the same thing with `"src": "wand"`.

## Files

| File | What it does |
|---|---|
| `config.py` | All shared settings (topics, gestures, model size, paths). Change things here. |
| `features.py` | Turns one cast into 71 numbers. Run it on a CSV to see them. |
| `wand_listener.py` | MQTT listener that cuts the stream into casts. Used by record and classify. |
| `record.py` | Records training casts. |
| `train_rf.py` | Trains and evaluates the random forest. |
| `classify_live.py` | Live laptop classifier (the backup if on-device doesn't work). |
| `tools/` | Fake data and fake wand for testing without hardware. |

**Next up (Saturday):** `augment.py`, `export_model.py` (micromlgen to `model.h`), `train_cnn.py`.
