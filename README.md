# Spellcaster

A mixed-reality spellcasting game for an AI/ML class project. Cast spells with an IMU wand (ESP32-S3 + MPU6050), dodge monster attacks with your body (webcam + MediaPipe), and fight monsters in a browser game. Everything talks over MQTT.

| Folder | What's in it |
|---|---|
| `ml/` | Recording, feature extraction, random forest training, live classifier. Start with [ml/README.md](ml/README.md). |
| `game/` | The browser game (Runecaster). Open `game/index.html` and play with mouse and keyboard. |
| `firmware/wand/` | Wand ESP32 code (to do) |
| `firmware/rune/` | Rune station ESP32 code (cut for now, only if there's time) |
| `data/raw/` | Recorded casts: `<person>/<gesture>_<n>.csv` |
| `mosquitto.conf` | MQTT broker settings: `/opt/homebrew/sbin/mosquitto -c mosquitto.conf -v` |

## Quick test with no hardware

```bash
cd ml
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/fake_data.py
.venv/bin/python train_rf.py --data ../data/fake
```

See [ml/README.md](ml/README.md) for the live fake-wand demo.
