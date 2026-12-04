"""
Data augmentation: make extra, slightly different copies of each
recorded cast so the model sees more variety than we had time to record.

Each copy gets a random mix of:
  - rotation   up to 15 degrees: the wand held at a slightly different angle
  - stretch    0.8x to 1.2x: the same gesture done faster or slower
  - scale      0.9x to 1.1x: a gentler or harder swing
  - noise      a little random jitter, like a noisy sensor

Important: augment ONLY the training casts, never the test casts.
Otherwise the model gets tested on near-copies of what it trained on
and the accuracy number lies. train_rf.py handles this for you.

Run directly to see what it does to one cast:
    python augment.py ../data/fake/fake_a/circle_1.csv
"""
import sys

import numpy as np

MAX_ROTATION_DEG = 15
STRETCH = (0.8, 1.2)
SCALE = (0.9, 1.1)
ACCEL_NOISE = 0.03   # g
GYRO_NOISE = 3.0     # deg/s


def random_rotation(rng, max_deg=MAX_ROTATION_DEG):
    """A 3x3 rotation matrix: random axis, random angle up to max_deg."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = np.radians(rng.uniform(-max_deg, max_deg))
    # Rodrigues' formula: turns "axis + angle" into a rotation matrix
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def augment_cast(samples, duration, rng):
    """samples: array (readings x 6). Returns (new_samples, new_duration)."""
    s = np.asarray(samples, dtype=float)

    # Rotate accel and gyro together: both are 3D vectors in the wand's frame,
    # so tilting the wand tilts both the same way.
    r = random_rotation(rng)
    s = np.column_stack([s[:, :3] @ r.T, s[:, 3:] @ r.T])

    # Stretch in time: resample to a new number of readings.
    factor = rng.uniform(*STRETCH)
    n_new = max(5, int(round(len(s) * factor)))
    old_x = np.linspace(0, 1, len(s))
    new_x = np.linspace(0, 1, n_new)
    s = np.column_stack([np.interp(new_x, old_x, s[:, i]) for i in range(6)])
    # Faster gesture = shorter AND bigger rotation speed, so gyro scales by 1/factor.
    s[:, 3:] /= factor

    # Scale the motion (but not gravity): scale around the cast's average.
    k = rng.uniform(*SCALE)
    mean = s.mean(axis=0)
    s = mean + (s - mean) * k

    s[:, :3] += rng.normal(0, ACCEL_NOISE, (len(s), 3))
    s[:, 3:] += rng.normal(0, GYRO_NOISE, (len(s), 3))
    return s, duration * factor


def augment_many(samples, duration, n_copies, rng):
    return [augment_cast(samples, duration, rng) for _ in range(n_copies)]


if __name__ == "__main__":
    from features import load_cast
    if len(sys.argv) != 2:
        raise SystemExit("usage: python augment.py path/to/cast.csv")
    samples, dur = load_cast(sys.argv[1])
    rng = np.random.default_rng(0)
    print(f"original: {len(samples)} readings, {dur:.2f} s, peak gyro {np.abs(samples[:, 3:]).max():.0f} deg/s")
    for i, (s, d) in enumerate(augment_many(samples, dur, 5, rng), 1):
        print(f"copy {i}:   {len(s)} readings, {d:.2f} s, peak gyro {np.abs(s[:, 3:]).max():.0f} deg/s")
