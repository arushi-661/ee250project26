"""
Keeps a running record of how the model is getting better, in two files
that ARE committed to git (unlike eval/):

  progress/training_log.csv   one row every time train_rf.py runs:
                              accuracy on held-out recordings
  progress/live_test_log.csv  one row per tools/live_test.py session:
                              accuracy on brand-new casts the model has
                              never seen, made the way you actually play

    python progress.py        # print both as tables
"""
import csv
import datetime
from pathlib import Path

DIR = Path(__file__).resolve().parent / "progress"
TRAIN_LOG = DIR / "training_log.csv"
LIVE_LOG = DIR / "live_test_log.csv"

TRAIN_COLS = ["when", "casts", "people", "augment", "reverse", "cv_accuracy",
              "backwards_accuracy", "lopo_accuracy", "game_test_accuracy", "game_test_top_guess", "threshold", "correct_at_threshold",
              "wrong_at_threshold", "junk_cast_at_threshold", "note"]
LIVE_COLS = ["when", "person", "model_trained", "model_casts", "threshold", "casts",
             "accuracy", "top_guess_accuracy", "per_shape"]


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def _append(path, cols, row):
    DIR.mkdir(exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in cols})


def log_training(results, best, note=""):
    pct = lambda v: "" if v is None else f"{100 * v:.1f}"
    _append(TRAIN_LOG, TRAIN_COLS, {
        "when": now(), "casts": results["n_casts"], "people": len(results["people"]),
        "augment": results["augment"], "reverse": int(results["reverse"]),
        "cv_accuracy": pct(results["random_cv_accuracy"]),
        "backwards_accuracy": pct(results.get("backwards_accuracy")),
        "lopo_accuracy": pct(results.get("lopo_accuracy")),
        "game_test_accuracy": pct(results.get("game_test_accuracy")),
        "game_test_top_guess": pct(results.get("game_test_top_guess")),
        "threshold": best["threshold"], "correct_at_threshold": f"{100 * best['correct']:.1f}",
        "wrong_at_threshold": f"{100 * best['wrong_spell']:.1f}", "junk_cast_at_threshold": f"{100 * best['junk_cast']:.1f}",
        "note": note,
    })


def log_live(row):
    _append(LIVE_LOG, LIVE_COLS, {"when": now(), **row})


def show(path, cols):
    if not path.exists():
        print(f"(no {path.name} yet)\n")
        return
    rows = list(csv.DictReader(open(path)))
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print(path.name)
    print("  " + "  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  " + "  ".join(str(r[c]).ljust(widths[c]) for c in cols))
    print()


if __name__ == "__main__":
    show(TRAIN_LOG, TRAIN_COLS)
    show(LIVE_LOG, LIVE_COLS)
