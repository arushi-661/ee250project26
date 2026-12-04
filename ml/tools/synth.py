"""
Makes FAKE wand casts so the pipeline can be tested before the real
wand works. The shapes are rough guesses at what each gesture looks
like on an IMU. Never mix fake data into the real training set.
"""
import numpy as np

HZ = 100


def _bump(n, start=0.0, end=1.0):
    """A smooth hill from 0 up to 1 and back to 0 (half a sine wave)."""
    x = np.linspace(0, 1, n)
    out = np.zeros(n)
    inside = (x >= start) & (x <= end)
    out[inside] = np.sin(np.pi * (x[inside] - start) / (end - start))
    return out


def _push(n):
    """Speed up then slow down: what an accelerometer sees in a straight swipe."""
    x = np.linspace(0, 1, n)
    return np.sin(2 * np.pi * x)


def fake_cast(gesture, rng, style=1.0):
    """Return an array (readings x 6): ax ay az gx gy gz."""
    dur = {
        "stab": rng.uniform(0.25, 0.45),
        "circle": rng.uniform(0.8, 1.4),
        "junk": rng.uniform(0.3, 1.5),
    }.get(gesture, rng.uniform(0.4, 0.9))
    n = int(dur * HZ)
    a = style * rng.uniform(0.8, 1.2)     # how hard this cast is
    s = np.zeros((n, 6))
    s[:, 2] = 1.0                          # gravity on z when held still

    if gesture == "left":
        s[:, 0] -= 1.5 * a * _push(n)
        s[:, 5] -= 250 * a * _bump(n)
    elif gesture == "right":
        s[:, 0] += 1.5 * a * _push(n)
        s[:, 5] += 250 * a * _bump(n)
    elif gesture == "up":
        s[:, 2] += 1.5 * a * _push(n)
        s[:, 3] += 250 * a * _bump(n)
    elif gesture == "down":
        s[:, 2] -= 1.5 * a * _push(n)
        s[:, 3] -= 250 * a * _bump(n)
    elif gesture == "stab":
        s[:, 1] += 3.0 * a * _push(n)
        s[:, 4] += 60 * a * rng.normal() * _bump(n)
    elif gesture == "circle":
        x = np.linspace(0, 2 * np.pi, n)
        s[:, 0] += 1.2 * a * np.sin(x)
        s[:, 2] += 1.2 * a * np.cos(x) - 1.2 * a
        s[:, 3] += 200 * a * np.cos(x)
        s[:, 5] += 200 * a * np.sin(x)
    elif gesture == "junk":
        # a few random slow wobbles on every axis
        x = np.linspace(0, 1, n)
        for i in range(6):
            amp = rng.uniform(0.2, 1.0) * (150 if i >= 3 else 0.8)
            s[:, i] += amp * np.sin(2 * np.pi * rng.uniform(0.5, 3) * x + rng.uniform(0, 6))
    else:
        raise ValueError(gesture)

    # a slightly different wrist angle every time
    tilt = rng.normal(0, 0.15)
    ax, az = s[:, 0].copy(), s[:, 2].copy()
    s[:, 0] = ax * np.cos(tilt) - az * np.sin(tilt)
    s[:, 2] = ax * np.sin(tilt) + az * np.cos(tilt)

    s[:, :3] += rng.normal(0, 0.05, (n, 3))   # sensor noise
    s[:, 3:] += rng.normal(0, 5, (n, 3))
    return s
