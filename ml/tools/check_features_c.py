"""
Checks that the C features (firmware/wand/src/features.h) give the same
numbers as the Python features (features.py). Run this every time you
change either one.

    python tools/check_features_c.py              # uses data/fake
    python tools/check_features_c.py ../data/raw

Needs a C compiler (on a Mac: xcode-select --install).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from features import cast_features, feature_names, load_cast  # noqa: E402

FW = config.ROOT / "firmware" / "wand"
BIN = config.ROOT / "ml" / "tools" / "features_cli"


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else config.ROOT / "data" / "fake"
    files = sorted(data.glob("*/*.csv"))[::7][:40]   # a spread of gestures and people
    if not files:
        raise SystemExit(f"no casts in {data}. Try: python tools/fake_data.py")

    subprocess.run(["cc", "-O2", "-o", str(BIN), str(FW / "test" / "features_cli.c"), "-lm"], check=True)

    names = feature_names()
    worst = (0.0, "", "")
    for path in files:
        samples, dur = load_cast(path)
        py = cast_features(samples, dur)
        out = subprocess.run([str(BIN), str(path)], capture_output=True, text=True, check=True).stdout
        c = np.array([float(v) for v in out.split()])
        # relative error, with a floor so tiny numbers near 0 don't blow up
        err = np.abs(c - py) / np.maximum(np.abs(py), 1e-2)
        i = int(err.argmax())
        if err[i] > worst[0]:
            worst = (float(err[i]), names[i], path.name)

    print(f"checked {len(files)} casts x {len(names)} features")
    print(f"worst difference: {worst[0]:.2e} ({worst[1]} in {worst[2]})")
    if worst[0] < 1e-3:
        print("PASS: C and Python features match")
    else:
        print("FAIL: they differ. The wand would classify differently from the laptop.")
        sys.exit(1)


if __name__ == "__main__":
    main()
