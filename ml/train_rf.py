"""
Train the random forest and measure how good it really is.

    python train_rf.py                    # real data in data/raw
    python train_rf.py --data ../data/fake
    python train_rf.py --augment 5        # add 5 augmented copies of every training cast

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
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

import config
from augment import augment_many, reverse_cast
from features import cast_features, feature_names, load_cast
import progress

THRESHOLDS = np.round(np.arange(0.30, 0.95, 0.05), 2)


def load_dataset(data_dir):
    """Returns raw casts (for augmentation), their features, labels and who recorded them."""
    casts, X, y, people = [], [], [], []
    for person_dir in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        for csv_path in sorted(person_dir.glob("*.csv")):
            label = csv_path.stem.rsplit("_", 1)[0]
            if label not in config.LABELS:
                continue
            samples, dur = load_cast(csv_path)
            if len(samples) < config.MIN_SAMPLES:
                continue
            casts.append((samples, dur))
            X.append(cast_features(samples, dur))
            y.append(label)
            people.append(person_dir.name)
    return casts, np.array(X), np.array(y), np.array(people)


def out_of_fold_probs(casts, X, y, splits, n_aug, classes, seed=0, reverse=False, back_probs=None):
    """Every cast gets predicted by a model that never saw it (or any
    augmented copy of it). Returns probabilities, one row per cast,
    columns in the order of `classes`."""
    rng = np.random.default_rng(seed)
    probs = np.zeros((len(y), len(classes)))
    for train_idx, test_idx in splits:
        X_train, y_train = [X[train_idx]], [y[train_idx]]
        if n_aug > 0 or reverse:   # augment training casts only
            for i in train_idx:
                for s, d in augment_many(*casts[i], n_aug, rng, reverse=reverse):
                    X_train.append([cast_features(s, d)])
                    y_train.append([y[i]])
        model = new_model().fit(np.vstack(X_train), np.concatenate(y_train))
        p = model.predict_proba(X[test_idx])
        for j, c in enumerate(model.classes_):   # a fold may be missing a class
            probs[test_idx, list(classes).index(c)] = p[:, j]
        if back_probs is not None:   # also test on the held-out casts played backwards
            pb = model.predict_proba(np.array([cast_features(*reverse_cast(*casts[i])) for i in test_idx]))
            for j, c in enumerate(model.classes_):
                back_probs[test_idx, list(classes).index(c)] = pb[:, j]
    return probs


def new_model():
    # class_weight="balanced": if junk has more casts than "zigzag", the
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
    # A wrong spell feels worse to the player than a missed one (a miss just
    # shows "?" and you cast again), so it costs double. An accidental cast
    # costs single: "junk_cast" is a share of the junk recordings, and real
    # accidental button presses are much rarer than real spells in a game.
    allowed = [r for r in rows if r["threshold"] >= config.MIN_THRESHOLD]
    return max(allowed, key=lambda r: r["correct"] - 2 * r["wrong_spell"] - r["junk_cast"])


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
    ap.add_argument("--augment", type=int, default=0, metavar="N",
                    help="add N augmented copies of every training cast (try 5)")
    ap.add_argument("--test", default=str(config.ROOT / "data" / "game"),
                    help="extra test casts never used for training (default: live_test.py casts in data/game)")
    ap.add_argument("--note", default="", help="a few words for progress/training_log.csv, e.g. 'added partner data'")
    ap.add_argument("--reverse", action="store_true",
                    help="also train on every cast played backwards (for shapes recorded in one direction only)")
    args = ap.parse_args()

    casts, X, y, people = load_dataset(args.data)
    if len(X) == 0:
        raise SystemExit(f"no casts found in {args.data}. Record some with record.py first.")
    print(f"\n{len(X)} casts, {X.shape[1]} features each, from {len(set(people))} people\n")
    print_counts(y, people)
    if args.augment:
        print(f"augmentation: {args.augment} extra copies of every training cast\n")
    if args.reverse:
        print("reverse: also training on every cast played backwards\n")
    results = {"n_casts": len(X), "people": sorted(set(people)), "augment": args.augment, "reverse": args.reverse}
    classes = np.array(sorted(set(y)))

    # ---- 1. random 5-fold ----
    folds = min(5, min(Counter(y).values()))
    if folds < 2:
        raise SystemExit("need at least 2 casts of every gesture")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    back = np.zeros((len(y), len(classes)))
    probs = out_of_fold_probs(casts, X, y, cv.split(X, y), args.augment, classes,
                              reverse=args.reverse, back_probs=back)
    pred = classes[probs.argmax(axis=1)]
    acc = accuracy_score(y, pred)
    print(f"1) random {folds}-fold accuracy: {acc:.1%}")
    results["random_cv_accuracy"] = acc
    spells = y != config.JUNK
    back_acc = accuracy_score(y[spells], classes[back.argmax(axis=1)][spells])
    print(f"   same held-out spells drawn BACKWARDS (simulated): {back_acc:.1%}")
    results["backwards_accuracy"] = back_acc
    eval_probs, eval_name = probs, "random split"

    # ---- 2. leave-one-person-out ----
    if len(set(people)) >= 2:
        lopo = out_of_fold_probs(casts, X, y, LeaveOneGroupOut().split(X, y, people),
                                 args.augment, classes, reverse=args.reverse)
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
    X_all, y_all = list(X), list(y)
    if args.augment or args.reverse:
        rng = np.random.default_rng(1)
        for (s0, d0), label in zip(casts, y):
            for s, d in augment_many(s0, d0, args.augment, rng, reverse=args.reverse):
                X_all.append(cast_features(s, d))
                y_all.append(label)
    model = new_model().fit(np.array(X_all), np.array(y_all))
    top = np.argsort(model.feature_importances_)[::-1][:8]
    names = feature_names()
    print("most useful features:", ", ".join(names[i] for i in top))

    config.MODEL_DIR.mkdir(exist_ok=True)
    trained = progress.now()
    joblib.dump({"model": model, "threshold": best["threshold"], "feature_names": names,
                 "trained": trained, "n_casts": len(X),
                 "augment": args.augment, "reverse": args.reverse},
                config.MODEL_PATH)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    out = config.RESULTS_DIR / ("rf" + ("_aug" if args.augment else "") + ("_rev" if args.reverse else "") + "_results.json")
    # ---- test on casts made while playing (never trained on) ----
    if Path(args.test).exists() and any(Path(args.test).glob("*/*.csv")):
        _, Xt, yt, _ = load_dataset(args.test)
        pt = model.predict_proba(Xt)
        said, conf = model.classes_[pt.argmax(1)], pt.max(1)
        fired = (said != config.JUNK) & (conf >= best["threshold"])
        results["game_test_casts"] = len(yt)
        results["game_test_accuracy"] = float(np.mean(fired & (said == yt)))
        results["game_test_top_guess"] = float(np.mean(said == yt))
        print(f"\n5) game-style test casts ({args.test}, never trained on): {len(yt)} casts")
        print(f"   cast correctly: {results['game_test_accuracy']:.0%}   top guess right: {results['game_test_top_guess']:.0%}")
    out.write_text(json.dumps(results, indent=2))
    progress.log_training(results, best, args.note)
    print(f"\nsaved model -> {config.MODEL_PATH}")
    print(f"logged -> {progress.TRAIN_LOG}  (python progress.py shows the history)")
    print(f"saved numbers -> {out}")


if __name__ == "__main__":
    main()
