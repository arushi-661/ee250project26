"""
Listens to the wand over MQTT and cuts the stream into casts.
Used by record.py and classify_live.py so both cut casts the same way.

How a cast gets cut out:
  1. Every IMU reading goes into a rolling buffer (last 10 seconds).
  2. The wand sends "grip down" and "grip up" messages with timestamps.
  3. On "grip up" we wait 0.15 s (the last batch of readings may still
     be on its way), then keep only readings timestamped between down
     and up. Timestamps come from the wand's own clock, so a slow
     Wi-Fi moment can't shift where the cast starts or ends.

Finished casts are put in the `casts` queue as
    ("cast", rows)   rows = list of [t_ms, ax, ay, az, gx, gy, gz]
    ("tap", None)    grip released too quickly (record.py uses this as "undo")
    ("long", None)   grip held too long, probably by accident
"""
import json
import queue
import threading
import time
from collections import deque

import paho.mqtt.client as mqtt

import config

LATE_BATCH_WAIT = 0.15   # seconds


class WandListener:
    def __init__(self, client_id):
        self.buf = deque(maxlen=config.SAMPLE_RATE_HZ * 10)   # each item: (arrival_time, row)
        self.lock = threading.Lock()
        self.casts = queue.Queue()
        self.down_t = None
        self.samples_seen = 0

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    # ---------- connection ----------
    def start(self):
        try:
            self.client.connect(config.BROKER_HOST, config.BROKER_PORT)
        except OSError:
            raise SystemExit(
                f"Could not reach the MQTT broker at {config.BROKER_HOST}:{config.BROKER_PORT}.\n"
                "Is Mosquitto running?  (brew services start mosquitto)"
            )
        self.client.loop_start()

    def wait_for_wand(self, seconds=3):
        """Return True if IMU data shows up within `seconds`."""
        end = time.time() + seconds
        while time.time() < end:
            if self.samples_seen > 0:
                return True
            time.sleep(0.1)
        return False

    def publish(self, topic, payload):
        self.client.publish(topic, payload)

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        client.subscribe([(config.TOPIC_IMU, 0), (config.TOPIC_TRIGGER, 0)])

    # ---------- incoming messages ----------
    def _on_message(self, client, userdata, msg):
        try:
            text = msg.payload.decode().strip()
            if msg.topic == config.TOPIC_IMU:
                self._on_imu(json.loads(text))
            elif msg.topic == config.TOPIC_TRIGGER:
                self._on_trigger(text)
        except (ValueError, KeyError, TypeError) as e:
            print(f"[warn] bad message on {msg.topic}: {e}")

    def _on_imu(self, data):
        now = time.time()
        with self.lock:
            for row in data["s"]:          # row = [t_ms, ax, ay, az, gx, gy, gz]
                if len(row) == 7:
                    self.buf.append((now, [float(v) for v in row]))
                    self.samples_seen += 1

    def _on_trigger(self, text):
        # Accept {"t": 123, "down": 1}  or just "1" / "0".
        if text.startswith("{"):
            d = json.loads(text)
            down, t = bool(int(d["down"])), d.get("t")
        else:
            down, t = text in ("1", "down", "true"), None
        if t is None:   # no timestamp sent: use the newest reading's time instead
            with self.lock:
                t = self.buf[-1][1][0] if self.buf else 0
        t = float(t)

        if down:
            self.down_t = t
        elif self.down_t is not None:
            start, self.down_t = self.down_t, None
            threading.Timer(LATE_BATCH_WAIT, self._finish, (start, t)).start()

    def _finish(self, start, end):
        seconds = (end - start) / 1000.0
        if seconds > config.MAX_CAST_SECONDS:
            self.casts.put(("long", None))
            return
        with self.lock:
            rows = [r for _, r in self.buf if start <= r[0] <= end]
        if len(rows) < config.MIN_SAMPLES:
            self.casts.put(("tap", None))
        else:
            self.casts.put(("cast", rows))

    # ---------- no-grip fallback ----------
    def capture_window(self, seconds):
        """Record everything that arrives in the next `seconds` (for when
        the grip trigger isn't working yet). Uses laptop arrival time, so
        it's a bit less precise than the trigger."""
        start = time.time()
        time.sleep(seconds + LATE_BATCH_WAIT)
        with self.lock:
            return [r for arrived, r in self.buf if start <= arrived <= start + seconds + LATE_BATCH_WAIT]
