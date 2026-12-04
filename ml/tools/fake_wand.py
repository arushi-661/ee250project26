"""
Pretends to be the wand: sends the exact MQTT messages the real
firmware should send. Use it to test record.py and classify_live.py
before the wand works, and as a reference for the firmware author.

    python tools/fake_wand.py

Then type a gesture name (horizontal, vertical, slash, backslash, vee,
caret, circle, zigzag, junk)
and press Enter to "cast" it.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from synth import fake_cast  # noqa: E402

BATCH = 10   # the real wand sends 10 readings per message


def now_ms():
    return int(time.time() * 1000)


def main():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"fake_wand_{os.getpid()}")
    try:
        client.connect(config.BROKER_HOST, config.BROKER_PORT)
    except OSError:
        raise SystemExit("Could not reach the MQTT broker. Is Mosquitto running? (see README)")
    client.loop_start()
    rng = np.random.default_rng()

    # What to send next: a queue of readings. When empty, the wand is "held still".
    pending = []
    lock = threading.Lock()

    def stream():
        batch = []
        while True:
            with lock:
                row = pending.pop(0) if pending else None
            if row is None:   # resting: gravity + a little noise
                row = [*rng.normal(0, 0.03, 2), 1 + rng.normal(0, 0.03), *rng.normal(0, 2, 3)]
            batch.append([now_ms()] + [round(float(v), 4) for v in row])
            if len(batch) == BATCH:
                client.publish(config.TOPIC_IMU, json.dumps({"s": batch}))
                batch = []
            time.sleep(1 / config.SAMPLE_RATE_HZ)

    threading.Thread(target=stream, daemon=True).start()
    print("fake wand streaming. Type a gesture and press Enter (Ctrl+C to quit).")
    print("options:", ", ".join(config.LABELS))

    while True:
        g = input("> ").strip()
        if g not in config.LABELS:
            print("unknown gesture")
            continue
        cast = fake_cast(g, rng)
        client.publish(config.TOPIC_TRIGGER, json.dumps({"t": now_ms(), "down": 1}))
        with lock:
            pending.extend(cast.tolist())
        time.sleep(len(cast) / config.SAMPLE_RATE_HZ + 0.02)
        client.publish(config.TOPIC_TRIGGER, json.dumps({"t": now_ms(), "down": 0}))
        print(f"cast {g} ({len(cast)} readings)")


if __name__ == "__main__":
    main()
