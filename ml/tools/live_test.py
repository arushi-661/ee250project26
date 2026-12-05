"""
Live accuracy test: the honest "how good is it really" number.

It asks you for a random shape, you cast it the way you play the game,
and it checks what the current model says. Every cast is brand new (the
model has never seen it), so this is the number to track as the model
improves. Each session adds one row to progress/live_test_log.csv.

The casts are also saved, labelled, to data/game/<person>/, so they can be
used as training data next time (game-style casts are exactly what the
model needs). Only test a model on casts it was NOT trained on: a new
session always makes new casts, so that is automatic.

    cd ml && .venv/bin/python tools/live_test.py          # 3 of each shape
    .venv/bin/python tools/live_test.py --each 5
"""
import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
import progress  # noqa: E402
from features import cast_features  # noqa: E402
from record import next_number, save  # noqa: E402
from wand_listener import WandListener  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--each", type=int, default=3, help="casts of each shape (default 3)")
    args = ap.parse_args()

    bundle = joblib.load(config.MODEL_PATH)
    model, threshold = bundle["model"], bundle["threshold"]
    person = input("Who is casting? (one word): ").strip().lower()
    if not person.isidentifier():
        raise SystemExit("use one word with only letters/numbers")
    folder = config.ROOT / "data" / "game" / person
    folder.mkdir(parents=True, exist_ok=True)

    asks = [g for g in config.GESTURES for _ in range(args.each)]
    random.shuffle(asks)
    w = WandListener(client_id=f"live_test_{person}")
    w.start()
    print(f"\nmodel trained {bundle.get('trained', '?')} on {bundle.get('n_casts', '?')} casts, cutoff {threshold:.2f}")
    print("Cast each shape the way you would in the game. Quick tap = redo the last one.\n")

    results = []   # (asked, said, conf)
    i = 0
    while i < len(asks):
        g = asks[i]
        print(f"[{i + 1}/{len(asks)}] cast: {g.upper()}", flush=True)
        kind, rows = w.casts.get()
        if kind == "tap":
            if results:
                results.pop(); i -= 1
                print("   undone, redo it")
            continue
        if kind != "cast":
            print("   held too long, try again")
            continue
        rows = np.array(rows)
        save(rows, folder / f"{g}_{next_number(folder, g)}.csv")
        p = model.predict_proba([cast_features(rows[:, 1:], (rows[-1, 0] - rows[0, 0]) / 1000)])[0]
        k = p.argmax()
        said, conf = model.classes_[k], p[k]
        fired = said != config.JUNK and conf >= threshold
        mark = "OK " if fired and said == g else ("?  " if not fired else "BAD")
        print(f"   {mark} model: {said} {conf:.2f}" + ("" if fired else "  (under the cutoff, shows ? in the game)"))
        results.append((g, said, conf, fired))
        i += 1

    ok = sum(1 for g, s, c, f in results if f and s == g)
    top = sum(1 for g, s, c, f in results if s == g)
    per = defaultdict(lambda: [0, 0])
    for g, s, c, f in results:
        per[g][1] += 1
        per[g][0] += int(f and s == g)
    per_txt = " ".join(f"{g}:{a}/{n}" for g, (a, n) in per.items())
    print(f"\nlive accuracy: {ok}/{len(results)} = {ok / len(results):.0%}  (cast correctly, over the cutoff)")
    print(f"top guess right: {top}/{len(results)} = {top / len(results):.0%}  (ignoring the cutoff)")
    print("per shape:", per_txt)
    progress.log_live({
        "person": person, "model_trained": bundle.get("trained", ""), "model_casts": bundle.get("n_casts", ""),
        "threshold": threshold, "casts": len(results), "accuracy": f"{100 * ok / len(results):.1f}",
        "top_guess_accuracy": f"{100 * top / len(results):.1f}", "per_shape": per_txt,
    })
    print(f"logged -> {progress.LIVE_LOG}.  Casts saved in {folder}")


if __name__ == "__main__":
    main()
