# Wand firmware (ESP32-S3 + MPU6050)

Reads the IMU 100 times a second, streams it to the laptop over MQTT, and classifies each cast **on the wand itself** using the random forest exported from Python.

## Wiring

| MPU6050 | ESP32-S3 |
|---|---|
| VCC | 3V3 |
| GND | GND |
| SDA | GPIO 8 |
| SCL | GPIO 9 |

**Trigger** (pick one, set `TRIGGER_MODE` in `wand_config.h`):
- **Push button:** one leg to GPIO 4, the other to GND. No resistor needed (the internal pull-up is used).
- **Foil touch pad:** a wire from GPIO 4 to a strip of aluminum foil on the grip. At boot the wand measures the pad untouched for 0.5 s, so **don't hold the grip while it starts up**.

Different pins on your board? Change them in `wand_config.h`.

## Setup

1. Copy `src/wand_config.example.h` to `src/wand_config.h` and fill in the Wi-Fi name and password and the laptop's IP (`ipconfig getifaddr en0` on the laptop). `wand_config.h` is in `.gitignore`, so your password stays off GitHub.
2. Start the broker on the laptop with our config (see `ml/README.md`). The wand can't connect to Mosquitto's default config.
3. Build and upload from this folder:

```bash
~/.platformio/penv/bin/pio run -t upload
```

4. Watch what it's doing:

```bash
~/.platformio/penv/bin/pio device monitor
```

## LED colors

| Color | Meaning |
|---|---|
| Blinking red | MPU6050 not found: check the wiring |
| Dim red | connecting to Wi-Fi |
| Orange | connecting to MQTT |
| Green | grip held, recording a cast |
| Blue | spell cast |
| Gold | critical spell (confidence 0.9 or more) |
| Dim white | cast ignored (junk or low confidence) |

## Modes

The laptop scripts switch these automatically over `wand/mode`:

| Mode | Set by | What the wand does |
|---|---|---|
| `play` (default) | startup, and when record.py or classify_live.py quits | streams + classifies on the wand |
| `record` | record.py | streams only |
| `laptop` | classify_live.py | streams only (the laptop classifies) |

## Updating the model

After training on new data:

```bash
cd ml
.venv/bin/python train_rf.py
.venv/bin/python export_model.py
```

Then upload the firmware again. `export_model.py` checks that the C model gives the same answers as Python before you upload. `src/model.h` currently comes from **fake data**, so re-export once you've recorded real casts.

## For the write-up

Every `wand/spell` from the wand includes `infer_us`: how long features plus the forest took on the ESP32, in microseconds. Compare that with the laptop's time (printed by classify_live.py) and the network delay the game shows.
