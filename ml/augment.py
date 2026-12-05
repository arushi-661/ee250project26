"""
Data augmentation: make extra, slightly different copies of each
recorded cast so the model sees more variety than we had time to record.

Each copy gets a random mix of:
  - rotation   up to 15 degrees: the wand held at a slightly different angle
  - stretch    0.4x to 1.25x: the same gesture done (much) faster or slower.
               Real game casts were ~2x faster than calm recordings, so the
               range leans fast. Physics: doing a motion k times faster makes
               rotation speed k times bigger and acceleration k^2 times bigger
               (gravity stays the same).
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
STRETCH = (0.4, 1.25)   # duration factor: 0.4 = 2.5x faster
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
    # Picked on a log scale so "2x faster" is as likely as "2x slower" within the range.
    factor = float(np.exp(rng.uniform(np.log(STRETCH[0]), np.log(STRETCH[1]))))
    n_new = max(5, int(round(len(s) * factor)))
    old_x = np.linspace(0, 1, len(s))
    new_x = np.linspace(0, 1, n_new)
    s = np.column_stack([np.interp(new_x, old_x, s[:, i]) for i in range(6)])
    # Faster gesture = shorter AND bigger rotation speed, so gyro scales by 1/factor,
    # and the motion part of accel (not gravity) by 1/factor^2.
    s[:, 3:] /= factor
    gravity = s[:, :3].mean(axis=0)
    s[:, :3] = gravity + (s[:, :3] - gravity) / factor ** 2
    s[:, :3] = np.clip(s[:, :3], -4, 4)   # the sensor tops out at +-4 g
    s[:, 3:] = np.clip(s[:, 3:], -500, 500)   # and +-500 deg/s

    # Scale the motion (but not gravity): scale around the cast's average.
    k = rng.uniform(*SCALE)
    mean = s.mean(axis=0)
    s = mean + (s - mean) * k

    s[:, :3] += rng.normal(0, ACCEL_NOISE, (len(s), 3))
    s[:, 3:] += rng.normal(0, GYRO_NOISE, (len(s), 3))
    return s, duration * factor


def reverse_cast(samples, duration):
    """The same gesture drawn the other way (right-to-left instead of left-to-right).

    Drawing a shape backwards is the same motion played in reverse:
      - gyro (rotation speed) flips sign: turning left becomes turning right
      - accel does NOT flip: it is the change of velocity, and reversing time
        twice cancels out (gravity stays pointing down, too)
    So: reverse the order of the readings and negate the gyro.
    """
    s = np.asarray(samples, dtype=float)[::-1].copy()
    s[:, 3:] *= -1
    return s, duration


def augment_many(samples, duration, n_copies, rng, reverse=False):
    """n_copies augmented copies. With reverse=True, also add the backwards
    version of the cast, and half the copies are made from it."""
    if not reverse:
        return [augment_cast(samples, duration, rng) for _ in range(n_copies)]
    back = reverse_cast(samples, duration)
    out = [back]
    for i in range(n_copies):
        out.append(augment_cast(*(back if i % 2 else (samples, duration)), rng))
    return out


if __name__ == "__main__":
    from features import load_cast
    if len(sys.argv) != 2:
        raise SystemExit("usage: python augment.py path/to/cast.csv")
    samples, dur = load_cast(sys.argv[1])
    rng = np.random.default_rng(0)
    print(f"original: {len(samples)} readings, {dur:.2f} s, peak gyro {np.abs(samples[:, 3:]).max():.0f} deg/s")
    for i, (s, d) in enumerate(augment_many(samples, dur, 5, rng), 1):
        print(f"copy {i}:   {len(s)} readings, {d:.2f} s, peak gyro {np.abs(s[:, 3:]).max():.0f} deg/s")
