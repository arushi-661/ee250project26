"""
Train the random forest and measure how good it really is.

    python train_rf.py                    # real data in data/raw
    python train_rf.py --data ../data/fake

What it reports:
  1. Random 5-fold test: every cast is tested by a model that never
     saw it. Easy test, usually a high number.
  2. Leave-one-person-out (needs 2+ people): train on everyone except
     one person, test on that person. This is the honest number:
     "how well does it work for someone it has never seen?"
  3. Threshold table: if we only cast when confidence >= X, how many
     real spells work vs how many junk movements cast by accident.
  4. Confusion matrix: which gestures get mixed up with which.

Saves the final model (trained on ALL data) to models/rf.joblib and
the numbers to eval/rf_results.json for the write-up.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict

import config
from features import cast_features, feature_names, load_cast

THRESHOLDS = np.round(np.arange(0.30, 0.95, 0.05), 2)


def load_dataset(data_dir):
    X, y, people = [], [], []
    for person_dir in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        for csv_path in sorted(person_dir.glob("*.csv")):
            label = csv_path.stem.rsplit("_", 1)[0]
            if label not in config.LABELS:
                continue
            samples, dur = load_cast(csv_path)
            if len(samples) < config.MIN_SAMPLES:
                continue
            X.append(cast_features(samples, dur))
            y.append(label)
            people.append(person_dir.name)
    return np.array(X), np.array(y), np.array(people)


def new_model():
    # class_weight="balanced": if junk has more casts than "stab", the
    # model isn't rewarded for just guessing the common class.
    return RandomForestClassifier(
        n_estimators=config.N_TREES, max_depth=config.MAX_DEPTH,
        class_weight="balanced", random_state=0, n_jobs=-1,
    )


def print_counts(y, people):
    counts = Counter(zip(people, y))
    names = sorted(set(people))
    print("casts per person:")
    print("  " + "".join(f"{l:>8}" for l in config.LABELS))
    for p in names:
        print(f"  {p}: " + " ".join(f"{counts[(p, l)]:>7}" for l in config.LABELS))
    print()


def threshold_table(y, probs, classes):
    """For each threshold: % of real spells that cast correctly,
    % that cast the WRONG spell, and % of junk that casts anything."""
    best_idx = probs.argmax(axis=1)
    pred = classes[best_idx]
    conf = probs.max(axis=1)
    real = y != config.JUNK
    junk = ~real
    rows = []
    for t in THRESHOLDS:
        fires = (conf >= t) & (pred != config.JUNK)
        correct = np.mean(fires[real] & (pred[real] == y[real])) if real.any() else 0
        wrong = np.mean(fires[real] & (pred[real] != y[real])) if real.any() else 0
        false_cast = np.mean(fires[junk]) if junk.any() else 0
        rows.append({"threshold": float(t), "correct": float(correct),
                     "wrong_spell": float(wrong), "junk_cast": float(false_cast)})
    return rows


def pick_threshold(rows):
    # A wrong spell or an accidental cast feels worse to the player than
    # a missed one, so they cost more in this score.
    allowed = [r for r in rows if r["threshold"] >= config.MIN_THRESHOLD]
    return max(allowed, key=lambda r: r["correct"] - 2 * r["wrong_spell"] - 2 * r["junk_cast"])


def print_confusion(y, pred, title):
    labels = [l for l in config.LABELS if l in set(y)]
    cm = confusion_matrix(y, pred, labels=labels)
    print(title + "  (rows = what was cast, columns = what the model said)")
    print(" " * 9 + "".join(f"{l[:6]:>7}" for l in labels))
    for l, row in zip(labels, cm):
        print(f"  {l:<7}" + "".join(f"{v:>7}" for v in row))
    print()
    return labels, cm.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.RAW_DIR))
    args = ap.parse_args()

    X, y, people = load_dataset(args.data)
    if len(X) == 0:
        raise SystemExit(f"no casts found in {args.data}. Record some with record.py first.")
    print(f"\n{len(X)} casts, {X.shape[1]} features each, from {len(set(people))} people\n")
    print_counts(y, people)
    results = {"n_casts": len(X), "people": sorted(set(people))}

    # ---- 1. random 5-fold ----
    folds = min(5, min(Counter(y).values()))
    if folds < 2:
        raise SystemExit("need at least 2 casts of every gesture")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    probs = cross_val_predict(new_model(), X, y, cv=cv, method="predict_proba")
    classes = np.array(sorted(set(y)))   # same order sklearn uses
    pred = classes[probs.argmax(axis=1)]
    acc = accuracy_score(y, pred)
    print(f"1) random {folds}-fold accuracy: {acc:.1%}")
    results["random_cv_accuracy"] = acc
    eval_probs, eval_name = probs, "random split"

    # ---- 2. leave-one-person-out ----
    if len(set(people)) >= 2:
        lopo = cross_val_predict(new_model(), X, y, groups=people, cv=LeaveOneGroupOut(),
                                 method="predict_proba")
        lopo_pred = classes[lopo.argmax(axis=1)]
        lopo_acc = accuracy_score(y, lopo_pred)
        print(f"2) leave-one-person-out accuracy: {lopo_acc:.1%}   <- the honest number")
        per_person = {p: accuracy_score(y[people == p], lopo_pred[people == p]) for p in sorted(set(people))}
        for p, a in per_person.items():
            print(f"     tested on {p}: {a:.1%}")
        results["lopo_accuracy"] = lopo_acc
        results["lopo_per_person"] = per_person
        eval_probs, eval_name = lopo, "leave-one-person-out"
    else:
        print("2) leave-one-person-out: skipped (only 1 person so far)")
    print()

    # ---- 3. threshold ----
    rows = threshold_table(y, eval_probs, classes)
    best = pick_threshold(rows)
    print(f"3) confidence threshold ({eval_name}):")
    print("   thresh  correct  wrong spell  junk casts")
    for r in rows:
        mark = "  <- chosen" if r is best else ""
        print(f"    {r['threshold']:.2f}   {r['correct']:6.1%}   {r['wrong_spell']:8.1%}   "
              f"{r['junk_cast']:8.1%}{mark}")
    print()
    results["threshold_table"] = rows
    results["threshold"] = best["threshold"]

    # ---- 4. confusion ----
    labels, cm = print_confusion(y, classes[eval_probs.argmax(axis=1)], f"4) confusion matrix ({eval_name})")
    results["confusion_labels"], results["confusion"] = labels, cm

    # ---- final model on all data ----
    model = new_model().fit(X, y)
    top = np.argsort(model.feature_importances_)[::-1][:8]
    names = feature_names()
    print("most useful features:", ", ".join(names[i] for i in top))

    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": best["threshold"], "feature_names": names},
                config.MODEL_PATH)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    out = config.RESULTS_DIR / "rf_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nsaved model -> {config.MODEL_PATH}")
    print(f"saved numbers -> {out}")


if __name__ == "__main__":
    main()
