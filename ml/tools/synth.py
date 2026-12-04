"""
Makes FAKE wand casts so the pipeline can be tested before the real
wand works. Never mix fake data into the real training set.

How a fake cast is made: the wand tip traces the shape in the air (in a
flat plane facing the screen, about half a metre across), slowing down at
corners like a real hand does. From that path we work out what an IMU
strapped to the wand would read:
  - accelerometer = how fast the velocity changes, plus gravity
  - gyroscope     = how fast the wand rotates (tip speed / arm length)
"""
import numpy as np

HZ = 100
ARM = 0.45   # metres from the elbow to the wand tip

# Shapes in the air, x to the right and y UP (metres are added later).
SHAPES = {
    "horizontal": [(0, 0), (1, 0)],
    "vertical":   [(0, 1), (0, 0)],
    "slash":      [(0, 0), (1, 1)],
    "backslash":  [(0, 1), (1, 0)],
    "vee":        [(0, 1), (.5, 0), (1, 1)],
    "caret":      [(0, 0), (.5, 1), (1, 0)],
    "zigzag":     [(0, 1), (1, 1), (0, 0), (1, 0)],
}


def _min_jerk(n):
    """0 -> 1 with a smooth start and stop, like a natural hand movement."""
    tau = np.linspace(0, 1, n)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def _trace(gesture, rng, size, dur):
    """Return the tip path as an array (readings x 2), in metres."""
    n = max(20, int(dur * HZ))
    if gesture == "circle":
        start = rng.uniform(0, 2 * np.pi)
        turn = rng.choice([-1, 1]) * 2 * np.pi
        ang = start + turn * _min_jerk(n)
        aspect = rng.uniform(.8, 1.25)
        return np.column_stack([np.cos(ang) * aspect, np.sin(ang)]) * size / 2
    pts = np.array(SHAPES[gesture], dtype=float)
    pts[:, 0] *= rng.uniform(.75, 1.3)        # some people draw wider
    if rng.random() < .5:                      # either direction counts
        pts = pts[::-1]
    lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    counts = np.maximum(5, np.round(n * lengths / lengths.sum())).astype(int)
    path = [pts[i] + np.outer(_min_jerk(c), pts[i + 1] - pts[i]) for i, c in enumerate(counts)]
    return np.vstack(path) * size


def fake_cast(gesture, rng, style=1.0):
    """Return an array (readings x 6): ax ay az gx gy gz (g and deg/s)."""
    if gesture == "junk":
        return _junk(rng)
    size = rng.uniform(.3, .55) * style
    segments = len(SHAPES.get(gesture, [0, 0, 0])) - 1
    dur = rng.uniform(.35, .55) * (2.2 if gesture == "circle" else segments) / style ** .5
    p = _trace(gesture, rng, size, dur)
    p += np.cumsum(rng.normal(0, .0008, p.shape), axis=0)   # hand tremor
    v = np.gradient(p, 1 / HZ, axis=0)
    a = np.gradient(v, 1 / HZ, axis=0)

    s = np.zeros((len(p), 6))
    s[:, 0] = a[:, 0] / 9.81                 # sideways acceleration
    s[:, 2] = a[:, 1] / 9.81 + 1.0           # up/down acceleration + gravity
    s[:, 1] = rng.normal(0, .05, len(p))     # forward: small random push
    s[:, 3] = np.degrees(v[:, 1] / ARM)      # pitch rate (tip moving up/down)
    s[:, 5] = np.degrees(-v[:, 0] / ARM)     # yaw rate (tip moving left/right)
    s[:, 4] = rng.normal(0, 8, len(p))       # roll: a little wrist twist
    return _finish(s, rng)


def _junk(rng):
    """Random non-spell movement: wobbles, a half gesture, picking the wand up."""
    n = int(rng.uniform(.3, 1.5) * HZ)
    x = np.linspace(0, 1, n)
    s = np.zeros((n, 6))
    s[:, 2] = 1.0
    for i in range(6):
        amp = rng.uniform(.1, .8) * (150 if i >= 3 else .7)
        s[:, i] += amp * np.sin(2 * np.pi * rng.uniform(.4, 3) * x + rng.uniform(0, 6))
    return _finish(s, rng)


def _finish(s, rng):
    tilt = rng.normal(0, .15)                # slightly different wrist angle each time
    ax, az = s[:, 0].copy(), s[:, 2].copy()
    s[:, 0] = ax * np.cos(tilt) - az * np.sin(tilt)
    s[:, 2] = ax * np.sin(tilt) + az * np.cos(tilt)
    s[:, :3] += rng.normal(0, .03, (len(s), 3))   # sensor noise
    s[:, 3:] += rng.normal(0, 3, (len(s), 3))
    return s
