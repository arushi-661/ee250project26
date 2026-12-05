"""
Live check while casting in play mode: for every cast, show what the WAND
decided next to what the same model in PYTHON decides on the laptop's copy
of the data, plus the model's top 3 guesses. Each cast is also saved to
data/live/ so it can be looked at (or added to training) later.

    cd ml && .venv/bin/python tools/live_debug.py

If the two columns disagree, the wand and the laptop see the cast
differently (a firmware bug). If they agree but are wrong, the model needs
better data for that shape.
"""
import json
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from features import cast_features  # noqa: E402
from record import save  # noqa: E402
from wand_listener import WandListener  # noqa: E402

bundle = joblib.load(config.MODEL_PATH)
model, threshold = bundle["model"], bundle["threshold"]
out = config.ROOT / "data" / "live"
out.mkdir(parents=True, exist_ok=True)

wand_said = []
lock = threading.Lock()

w = WandListener(client_id="live_debug")
_old = w._on_message


def on_message(client, userdata, msg):
    if msg.topic == "wand/debug":
        with lock:
            wand_said.append(json.loads(msg.payload))
    else:
        _old(client, userdata, msg)


_old_connect = w._on_connect


def on_connect(client, *args):
    _old_connect(client, *args)
    client.subscribe("wand/debug")


w.client.on_message = on_message
w.client.on_connect = on_connect
w.start()
print(f"model threshold {threshold:.2f}. Cast away (Ctrl-C to stop).\n")
print(f"{'#':>3}  {'wand says':<20} {'laptop says':<20} top 3 (laptop)")
n = len(list(out.glob("cast_*.csv")))
try:
    while True:
        kind, rows = w.casts.get()
        if kind != "cast":
            continue
        time.sleep(0.4)   # give the wand's answer time to arrive
        n += 1
        rows = np.array(rows)
        save(rows, out / f"cast_{n}.csv")
        dur = (rows[-1, 0] - rows[0, 0]) / 1000
        p = model.predict_proba([cast_features(rows[:, 1:], dur)])[0]
        order = np.argsort(p)[::-1]
        best = model.classes_[order[0]]
        laptop = best if (best != config.JUNK and p[order[0]] >= threshold) else f"({best})"
        laptop += f" {p[order[0]]:.2f}"
        with lock:
            wd = wand_said.pop(0) if wand_said else None
            wand_said.clear()
        wand = "-" if wd is None else (wd["gesture"] if wd["gesture"] != config.JUNK and wd["conf"] >= threshold else f"({wd['gesture']})") + f" {wd['conf']:.2f}"
        top3 = ", ".join(f"{model.classes_[i]} {p[i]:.2f}" for i in order[:3])
        print(f"{n:>3}  {wand:<20} {laptop:<20} {top3}   [{len(rows)} readings, {dur:.2f} s]")
except KeyboardInterrupt:
    print("\nsaved casts in", out)
