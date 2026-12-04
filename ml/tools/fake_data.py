"""
Writes fake casts into data/fake/ in the same format record.py uses,
so train_rf.py can be tested with no wand at all.

    python tools/fake_data.py
    python train_rf.py --data ../data/fake
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from synth import fake_cast  # noqa: E402

OUT = config.ROOT / "data" / "fake"
PEOPLE = {"fake_a": 0.9, "fake_b": 1.15}   # each fake person swings a bit differently
REPS = 20


def main():
    rng = np.random.default_rng(0)
    count = 0
    for person, style in PEOPLE.items():
        folder = OUT / person
        folder.mkdir(parents=True, exist_ok=True)
        for g in config.LABELS:
            for n in range(1, REPS + 1):
                s = fake_cast(g, rng, style)
                with open(folder / f"{g}_{n}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["t_ms"] + config.CHANNELS)
                    for i, row in enumerate(s):
                        w.writerow([i * 10] + [f"{v:.4f}" for v in row])
                count += 1
    print(f"wrote {count} fake casts to {OUT}")


if __name__ == "__main__":
    main()
