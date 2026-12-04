"""
A small 1D CNN on the raw (resampled) casts, evaluated EXACTLY like the
random forest, so the write-up can compare the two fairly.

    python train_cnn.py --data ../data/fake
    python train_cnn.py --augment 5

Needs PyTorch:  .venv/bin/pip install -r requirements-cnn.txt

Random forest vs CNN, the question we're answering:
  - The forest uses 91 numbers WE chose (mean, std, FFT bands, thirds...).
  - The CNN looks at the whole 64-step signal and learns its own
    patterns ("filters") from the data.
  - CNNs usually need more data. With ~280 casts, the forest may win.
    That is a real, interesting result either way: report it honestly.
"""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

import config
from augment import augment_many
from features import feature_names, resample
from train_rf import load_dataset, pick_threshold, print_confusion, threshold_table

EPOCHS = 60
BATCH_SIZE = 32


class GestureCNN(nn.Module):
    """6 channels x 64 steps -> 7 class scores.

    conv  : slides 32 small 5-step filters along the signal (learns little shapes like "spike")
    conv  : 64 filters that combine those shapes into bigger ones
    pool  : averages over time, so WHERE in the cast it happened matters less
    linear: turns the 64 numbers into one score per gesture
    """

    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(6, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def to_tensor_input(cast_list):
    """List of (samples, duration) -> array (casts x 6 channels x 64 steps)."""
    return np.stack([resample(np.asarray(s, dtype=float)).T for s, _ in cast_list]).astype(np.float32)


def train_one(X, y_idx, n_classes, seed):
    torch.manual_seed(seed)
    # Scale each channel to mean 0, std 1 (gyro is ~100x bigger than accel otherwise)
    mean = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True) + 1e-6
    Xt = torch.tensor((X - mean) / std)
    yt = torch.tensor(y_idx)
    model = GestureCNN(n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH_SIZE):
            b = order[i:i + BATCH_SIZE]
            if len(b) < 2:   # batch norm needs at least 2
                continue
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
    model.eval()
    return model, mean, std


def predict(model, mean, std, X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor((X - mean) / std)), dim=1).numpy()


def out_of_fold_probs(casts, y_idx, splits, n_aug, n_classes):
    rng = np.random.default_rng(0)
    probs = np.zeros((len(y_idx), n_classes))
    for fold, (train_idx, test_idx) in enumerate(splits):
        train_casts = [casts[i] for i in train_idx]
        train_y = list(y_idx[train_idx])
        if n_aug:
            for i in train_idx:
                train_casts += augment_many(*casts[i], n_aug, rng)
                train_y += [y_idx[i]] * n_aug
        model, mean, std = train_one(to_tensor_input(train_casts), np.array(train_y), n_classes, fold)
        probs[test_idx] = predict(model, mean, std, to_tensor_input([casts[i] for i in test_idx]))
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.RAW_DIR))
    ap.add_argument("--augment", type=int, default=0, metavar="N")
    args = ap.parse_args()

    casts, _, y, people = load_dataset(args.data)
    if not casts:
        raise SystemExit(f"no casts in {args.data}")
    classes = np.array(sorted(set(y)))
    y_idx = np.array([list(classes).index(l) for l in y])
    n_params = sum(p.numel() for p in GestureCNN(len(classes)).parameters())
    print(f"\n{len(casts)} casts, CNN with {n_params:,} weights, {EPOCHS} epochs per fold"
          + (f", augment x{args.augment}" if args.augment else "") + "\n")
    results = {"n_casts": len(casts), "n_params": n_params, "augment": args.augment}

    folds = min(5, min(np.bincount(y_idx)))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    t0 = time.time()
    probs = out_of_fold_probs(casts, y_idx, cv.split(y_idx, y_idx), args.augment, len(classes))
    acc = accuracy_score(y, classes[probs.argmax(1)])
    print(f"1) random {folds}-fold accuracy: {acc:.1%}   ({time.time() - t0:.0f} s)")
    results["random_cv_accuracy"] = acc
    eval_probs, eval_name = probs, "random split"

    if len(set(people)) >= 2:
        lopo = out_of_fold_probs(casts, y_idx, LeaveOneGroupOut().split(y_idx, y_idx, people),
                                 args.augment, len(classes))
        lopo_acc = accuracy_score(y, classes[lopo.argmax(1)])
        print(f"2) leave-one-person-out accuracy: {lopo_acc:.1%}   <- the honest number")
        results["lopo_accuracy"] = lopo_acc
        eval_probs, eval_name = lopo, "leave-one-person-out"
    print()

    rows = threshold_table(y, eval_probs, classes)
    best = pick_threshold(rows)
    print(f"3) best threshold ({eval_name}): {best['threshold']:.2f} -> {best['correct']:.1%} correct, "
          f"{best['wrong_spell']:.1%} wrong spell, {best['junk_cast']:.1%} junk casts\n")
    results["threshold"] = best
    labels, cm = print_confusion(y, classes[eval_probs.argmax(1)], f"4) confusion matrix ({eval_name})")
    results["confusion_labels"], results["confusion"] = labels, cm

    # Speed on the laptop, one cast at a time (like in the game)
    model, mean, std = train_one(to_tensor_input(casts), y_idx, len(classes), 0)
    one = to_tensor_input(casts[:1])
    t0 = time.perf_counter()
    for _ in range(200):
        predict(model, mean, std, one)
    ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"laptop inference: {ms:.2f} ms per cast")
    results["laptop_ms_per_cast"] = ms

    # Side by side with the forest, if train_rf.py has been run on the same data
    rf_file = config.RESULTS_DIR / ("rf_aug_results.json" if args.augment else "rf_results.json")
    if rf_file.exists():
        rf = json.loads(rf_file.read_text())
        if rf.get("n_casts") == len(casts):
            key = "lopo_accuracy" if "lopo_accuracy" in results and "lopo_accuracy" in rf else "random_cv_accuracy"
            print(f"\n{'':>14}{'forest':>10}{'CNN':>10}")
            label = "LOPO accuracy" if key == "lopo_accuracy" else "5-fold acc."
            print(f"{label:>14}{rf[key]:>10.1%}{results[key]:>10.1%}")
            print(f"{'size':>14}{str(len(feature_names())) + ' feats':>10}{n_params:>10,}")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    out = config.RESULTS_DIR / ("cnn_aug_results.json" if args.augment else "cnn_results.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nsaved numbers -> {out}")


if __name__ == "__main__":
    main()
