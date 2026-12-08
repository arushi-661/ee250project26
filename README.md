# Budgie Battle Royale

A motion-controlled spellcasting game for the EE 250 final project. You play as a budgie fighting birds of prey: draw glyphs in the air with an IMU wand (ESP32-S3 + MPU-6050) to cast spells, and dodge attacks with your body (webcam + MediaPipe). The wand classifies each glyph on the device itself with a random forest and sends the result to the browser game over MQTT.

## Team

- Arushi Mundergi
- Claire Li

## What's in this repo

| Folder | What's in it |
|---|---|
| `game/` | The browser game. `index.html` is Budgie Battle Royale; `monsters.html` is our earlier monster-themed version. |
| `firmware/wand/` | Wand ESP32 code: reads the MPU-6050, classifies casts on the wand, publishes over MQTT. See [firmware/wand/README.md](firmware/wand/README.md). |
| `ml/` | Recording, feature extraction, random forest training, model export to C, CNN comparison. See [ml/README.md](ml/README.md). |
| `data/raw/` | Recorded training casts: `<person>/<gesture>_<n>.csv` |
| `mosquitto.conf` | MQTT broker settings |

## How to run it

You need a Mac or PC with Python 3, Google Chrome, [Mosquitto](https://mosquitto.org/download/) and [PlatformIO](https://platformio.org/install/cli), plus the wand. The wand and the laptop must be on the same **2.4 GHz** Wi-Fi network (the ESP32 can't use 5 GHz). On an iPhone hotspot, turn on **Maximize Compatibility**.

### 1. Start the MQTT broker

From the repo folder:

```bash
mosquitto -c mosquitto.conf -v
```

On a Mac with Homebrew the full path is `/opt/homebrew/sbin/mosquitto`. It listens on port 1883 (wand and Python) and 9001 (WebSockets, for the browser game).

### 2. Flash the wand (first time, or after changing Wi-Fi)

```bash
cd firmware/wand/src
cp wand_config.example.h wand_config.h
```

Edit `wand_config.h`: set `WIFI_SSID`, `WIFI_PASS`, and `MQTT_HOST` to the laptop's IP address on that network (Mac: `ipconfig getifaddr en0`). This file is gitignored so passwords never get committed. Then plug the wand in over USB and upload:

```bash
cd firmware/wand
pio run -t upload
pio device monitor
```

The serial monitor should print that it joined Wi-Fi and connected to MQTT.

### 3. Start the game

```bash
cd game
python3 -m http.server 8765
```

Open http://localhost:8765 in Chrome and press **Space** to start.

- **Cast:** hold the wand button, draw a glyph, release.
- **Camera dodging:** press **C** and stand still for 3 seconds to calibrate, then lean, duck, raise one hand (shield) or both arms (Nova). Esc turns the camera off.
- **No hardware:** keys 1 to 8 cast glyphs, A / D / S / F dodge, M mutes.

### 4. (Optional) Retrain the model

```bash
cd ml
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python record.py                       # record labeled casts with the wand
.venv/bin/python train_rf.py --augment 5 --reverse
.venv/bin/python export_model.py --threshold 0.4 # writes firmware/wand/src/model.h
```

Then flash the wand again (step 2). `export_model.py` checks that the C version of the model gives exactly the same answers as Python before writing `model.h`.

To try the pipeline with no hardware:

```bash
cd ml
.venv/bin/python tools/fake_data.py
.venv/bin/python train_rf.py --data ../data/fake
```

The CNN comparison needs PyTorch: `.venv/bin/pip install -r requirements-cnn.txt`, then `.venv/bin/python train_cnn.py`.

## External libraries

**Wand firmware (C++, PlatformIO)**
- [Arduino core for ESP32](https://github.com/espressif/arduino-esp32) (`espressif32@6.13.0`): `WiFi` and `Wire` (I2C) libraries
- [PubSubClient](https://github.com/knolleary/pubsubclient) 2.8: MQTT client
- The MPU-6050 is read with plain I2C register calls, no sensor library

**Machine learning (Python)**
- [NumPy](https://numpy.org): resampling, features, FFT
- [scikit-learn](https://scikit-learn.org): random forest, cross-validation
- [joblib](https://joblib.readthedocs.io): saving the trained model
- [paho-mqtt](https://pypi.org/project/paho-mqtt/) 2.x: recording casts from the wand
- [PyTorch](https://pytorch.org): only for the 1D CNN comparison (`train_cnn.py`)

**Browser game (JavaScript, loaded from CDNs)**
- [MQTT.js](https://github.com/mqttjs/MQTT.js) 5.10.1: subscribes to the wand's topics over WebSockets
- [MediaPipe Tasks Vision](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) 0.10.14 with the `pose_landmarker_lite` model: webcam pose tracking
- Everything else (pixel-art rendering, game logic, glyph recognizer for mouse drawing) is plain JavaScript and the HTML canvas, no game engine

**Tools**
- [Eclipse Mosquitto](https://mosquitto.org): MQTT broker
- [PlatformIO](https://platformio.org): building and flashing the firmware

**AI Acknowledgement**
- AI Acknowledgements: We used Claude Code for this project to help us with the UI of our game, with implementing our architecture, debugging our ML pipeline, as well as creating our ReadMe. Claude Code is also added as a collaborator to our Github.  
