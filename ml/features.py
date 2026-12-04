"""
Turns one cast (a few hundred IMU readings) into ~71 numbers that
describe its shape. The random forest learns from these numbers.

Why not feed the raw readings straight in?
  - Casts have different lengths (a quick flick vs a slow circle), but
    a random forest needs the SAME number of inputs every time.
  - Summary numbers (how much it rotated, how jerky it was...) are
    less sensitive to tiny differences between two people's casts.

Everything here is simple math on purpose: the same steps get
rewritten in C (features.h) so the wand can classify by itself.

Run this file directly to print the features of one saved cast:
    python features.py ../data/raw/alex/left_1.csv
"""
import csv
import sys

import numpy as np

import config

# FFT bands, as ranges of frequency bins (bin 0 is the average, skipped).
# After resampling to 64 samples there are 33 bins (0..32).
FFT_BANDS = [(1, 2), (3, 5), (6, 10), (11, 32)]

STAT_NAMES = ["mean", "std", "min", "max", "range", "energy"] + [
    f"fft{lo}_{hi}" for lo, hi in FFT_BANDS
]
CHANNEL_NAMES = config.CHANNELS + ["amag"]   # amag = total acceleration


def load_cast(path):
    """Read one CSV saved by record.py.

    Returns (samples, duration_seconds), where samples is an
    array with one row per reading and 6 columns: ax ay az gx gy gz.
    """
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append([float(row["t_ms"])] + [float(row[c]) for c in config.CHANNELS])
    data = np.array(rows)
    t = data[:, 0]
    samples = data[:, 1:]
    duration = (t[-1] - t[0]) / 1000.0 if len(t) > 1 else 0.0
    return samples, duration


def resample(samples, n=config.RESAMPLE_N):
    """Stretch or squash a cast to exactly n readings (straight-line interpolation)."""
    old_x = np.linspace(0.0, 1.0, len(samples))
    new_x = np.linspace(0.0, 1.0, n)
    return np.column_stack([np.interp(new_x, old_x, samples[:, i]) for i in range(samples.shape[1])])


def channel_stats(x):
    """The 10 numbers computed for ONE channel (e.g. just gx)."""
    stats = [x.mean(), x.std(), x.min(), x.max(), x.max() - x.min(), np.mean(x ** 2)]

    # FFT: how much of the motion is slow vs fast wiggling.
    spectrum = np.abs(np.fft.rfft(x - x.mean())) ** 2 / len(x)
    for lo, hi in FFT_BANDS:
        stats.append(spectrum[lo:hi + 1].sum())
    return stats


def cast_features(samples, duration):
    """samples: array (readings x 6). Returns a 1D array of 71 numbers."""
    r = resample(np.asarray(samples, dtype=float))
    amag = np.sqrt(r[:, 0] ** 2 + r[:, 1] ** 2 + r[:, 2] ** 2)
    channels = np.column_stack([r, amag])           # 7 channels

    feats = []
    for i in range(channels.shape[1]):
        feats.extend(channel_stats(channels[:, i]))
    feats.append(duration)
    return np.array(feats)


def feature_names():
    names = [f"{ch}_{s}" for ch in CHANNEL_NAMES for s in STAT_NAMES]
    return names + ["duration"]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python features.py path/to/cast.csv")
        sys.exit(1)
    samples, dur = load_cast(sys.argv[1])
    f = cast_features(samples, dur)
    print(f"{len(samples)} readings, {dur:.2f} s, {len(f)} features\n")
    for name, value in zip(feature_names(), f):
        print(f"{name:>14}  {value:10.4f}")
