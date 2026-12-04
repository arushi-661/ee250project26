"""
Record training casts from the wand.

    python record.py              # uses the grip trigger
    python record.py --no-grip    # press Enter, then cast within 1.5 s

Each cast is saved as data/raw/<person>/<gesture>_<n>.csv.

Tips for good data:
  - Vary it a little: faster, slower, bigger, smaller, slightly
    different angles. The model only learns what it has seen.
  - For "junk", squeeze the grip while doing NON-spell things:
    picking the wand up, scratching your head, pointing at the
    screen, a half-finished gesture. In the game, an accidental
    squeeze like that should cast nothing.
  - Grip mode: a very quick tap of the grip deletes the last cast.
"""
import argparse
import csv

import config
from wand_listener import WandListener

NO_GRIP_SECONDS = 1.5


def next_number(folder, gesture):
    """Find the next free n so we never overwrite older recordings."""
    used = [int(p.stem.split("_")[-1]) for p in folder.glob(f"{gesture}_*.csv")
            if p.stem.split("_")[-1].isdigit()]
    return max(used, default=0) + 1


def save(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ms"] + config.CHANNELS)
        for r in rows:
            w.writerow([int(r[0])] + [f"{v:.4f}" for v in r[1:]])


def pick_gesture():
    print("\nWhich gesture?")
    for i, g in enumerate(config.LABELS, 1):
        print(f"  {i}. {g}")
    choice = input("number or name (q to quit): ").strip().lower()
    if choice in ("q", "quit"):
        return None
    if choice.isdigit() and 1 <= int(choice) <= len(config.LABELS):
        return config.LABELS[int(choice) - 1]
    if choice in config.LABELS:
        return choice
    print("not a gesture, try again")
    return pick_gesture()


def record_set(wand, folder, gesture, reps, use_grip):
    saved = []   # paths saved in this set, so a tap can undo the last one
    while len(saved) < reps:
        print(f"  [{len(saved) + 1}/{reps}] {gesture}: ", end="", flush=True)

        if use_grip:
            print("squeeze, cast, release...", flush=True)
            kind, rows = wand.casts.get()
            if kind == "tap":
                if saved:
                    gone = saved.pop()
                    gone.unlink()
                    print(f"     undo: deleted {gone.name}")
                else:
                    print("     (quick tap ignored)")
                continue
            if kind == "long":
                print("     grip held too long, not saved. Try again.")
                continue
        else:
            input("press Enter, then cast...")
            rows = wand.capture_window(NO_GRIP_SECONDS)
            if len(rows) < config.MIN_SAMPLES:
                print("     no data arrived. Is the wand streaming?")
                continue

        path = folder / f"{gesture}_{next_number(folder, gesture)}.csv"
        save(rows, path)
        saved.append(path)
        seconds = (rows[-1][0] - rows[0][0]) / 1000
        print(f"     saved {path.name}  ({len(rows)} readings, {seconds:.2f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-grip", action="store_true", help="use Enter instead of the grip trigger")
    ap.add_argument("--reps", type=int, default=20, help="casts per set (default 20)")
    args = ap.parse_args()

    person = input("Who is recording? (one word, e.g. alex): ").strip().lower()
    if not person.isidentifier():
        raise SystemExit("use one word with only letters/numbers")
    folder = config.RAW_DIR / person
    folder.mkdir(parents=True, exist_ok=True)

    wand = WandListener(client_id=f"recorder_{person}")
    wand.start()
    wand.publish(config.TOPIC_MODE, "record")
    if not wand.wait_for_wand():
        print("[warn] no IMU data yet on", config.TOPIC_IMU, "- is the wand on and connected?")

    try:
        while True:
            gesture = pick_gesture()
            if gesture is None:
                break
            have = len(list(folder.glob(f"{gesture}_*.csv")))
            print(f"{person} already has {have} '{gesture}' casts.")
            record_set(wand, folder, gesture, args.reps, use_grip=not args.no_grip)
    except KeyboardInterrupt:
        print()
    finally:
        wand.publish(config.TOPIC_MODE, "play")
        print("done. Recordings are in", folder)


if __name__ == "__main__":
    main()
