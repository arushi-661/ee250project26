"""
Classify casts live on the laptop and send spells to the game.
This is the backup if on-device classification isn't ready.

    python classify_live.py
    python classify_live.py --threshold 0.7

Publishes to wand/spell:
    {"t": <laptop ms>, "gesture": "left", "conf": 0.87, "src": "laptop"}
"""
import argparse
import json
import time

import joblib
import numpy as np

import config
from features import cast_features
from wand_listener import WandListener


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.MODEL_PATH))
    ap.add_argument("--threshold", type=float, help="override the threshold saved with the model")
    args = ap.parse_args()

    bundle = joblib.load(args.model)          # saved by train_rf.py
    model = bundle["model"]
    threshold = args.threshold if args.threshold is not None else bundle["threshold"]
    print(f"loaded model ({len(model.classes_)} classes), threshold {threshold:.2f}")

    wand = WandListener(client_id="classify_live")
    wand.start()
    # Tell the wand to stop classifying by itself, or every spell would be cast twice.
    wand.publish(config.TOPIC_MODE, "laptop")
    if not wand.wait_for_wand():
        print("[warn] no IMU data yet - is the wand on?")
    print("listening for casts (Ctrl+C to stop)\n")

    try:
        while True:
            kind, rows = wand.casts.get()
            if kind != "cast":
                continue
            t0 = time.perf_counter()
            arr = np.array(rows)
            duration = (arr[-1, 0] - arr[0, 0]) / 1000
            probs = model.predict_proba([cast_features(arr[:, 1:], duration)])[0]
            best = int(np.argmax(probs))
            gesture, conf = model.classes_[best], float(probs[best])
            ms = (time.perf_counter() - t0) * 1000

            if gesture == config.JUNK or conf < threshold:
                print(f"  no spell   (best guess {gesture} {conf:.2f})  {ms:.1f} ms")
                continue
            msg = {"t": int(time.time() * 1000), "gesture": gesture, "conf": round(conf, 3), "src": "laptop"}
            wand.publish(config.TOPIC_SPELL, json.dumps(msg))
            print(f"  SPELL {gesture:<7} {conf:.2f}  {ms:.1f} ms")
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        wand.publish(config.TOPIC_MODE, "play")   # hand classifying back to the wand
        time.sleep(0.2)


if __name__ == "__main__":
    main()
