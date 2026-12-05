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
- **Push button:** one leg to GPIO 5, the other to GND. No resistor needed (the internal pull-up is used).
- **Foil touch pad:** a wire from GPIO 5 to a strip of aluminum foil on the grip. At boot the wand measures the pad untouched for 0.5 s, so **don't hold the grip while it starts up**.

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

## Wi-Fi troubleshooting

Campus Wi-Fi (eduroam, USC Secure) won't work: the ESP32 can't do username sign-in, and those networks stop devices talking to each other. Use a **phone hotspot**.

- **iPhone:** Settings, Personal Hotspot, turn on **Maximize Compatibility** (the ESP32 only does 2.4 GHz). Keep that screen open while the wand connects.
- **The Mac needs a normal IPv4 address on the hotspot.** iPhones hint "IPv6 is enough" and newer Macs accept it, ending up with only `192.0.0.2`. Fix: `networksetup -setv6linklocal Wi-Fi` (undo with `networksetup -setv6automatic Wi-Fi`). Then `ipconfig getifaddr en0` shows `172.20.10.x`: put that in `MQTT_HOST` and flash again. It can change when you reconnect, so check it each session.
- At boot the wand prints the networks it can see and, if a join fails, a reason code. **Reason 204 with the right password** was this board's radio being too loud, so the firmware sets the Wi-Fi power to 8.5 dBm.
- `MQTT failed (-2)` means it can't reach the laptop: wrong `MQTT_HOST`, Mosquitto not running with `mosquitto.conf`, or the laptop is on a different network.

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
