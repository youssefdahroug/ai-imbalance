"""Day 27: does class weighting actually help when the classes are imbalanced?

Caltech-101 is naturally imbalanced (21 to 560 photos per category in this split). On top of
fixed ImageNet features, this compares four ways of training the classifier.

Protocol: every choice is made on the validation split; the test split is scored once, after the
configuration is locked.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data")       # written by prepare.py
SEED = 0


def save(key, value):
    path = os.path.join(HERE, "results.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    R[key] = value
    json.dump(R, open(path, "w"), indent=1)
    print(key, value, flush=True)


def load():
    splits = json.load(open(os.path.join(SRC, "splits.json")))
    Ftr = torch.load(os.path.join(SRC, "feat_train.pt"), weights_only=False)
    Fva = torch.load(os.path.join(SRC, "feat_val.pt"), weights_only=False)
    Fte = torch.load(os.path.join(SRC, "feat_test.pt"), weights_only=False)
    return splits, (Ftr["F"], Ftr["y"]), (Fva["F"], Fva["y"]), (Fte["F"], Fte["y"])


def macro_f1(pred, y, n_classes=101):
    f1s = []
    for c in range(n_classes):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def rare_recall(pred, y, rare):
    vals = [float((pred[y == c] == c).mean()) for c in rare if (y == c).any()]
    return float(np.mean(vals)) if vals else 0.0


def stage_data():
    splits, (Ftr, ytr), (Fva, yva), (Fte, yte) = load()
    counts = np.bincount(ytr.numpy(), minlength=101)
    present = counts[counts > 0]
    rare = np.argsort(counts)[:25]          # the 25 smallest classes in train
    save("data", {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte)),
                  "classes": int(len(present)),
                  "min_per_class": int(present.min()), "median_per_class": int(np.median(present)),
                  "max_per_class": int(present.max()),
                  "classes_under_40": int((present < 40).sum()),
                  "rarest_25_classes": [int(c) for c in rare],
                  "test_rows_in_rarest_25": int(np.isin(yte.numpy(), rare).sum())})


def logreg_run(C, class_weight, oversample_to=None):
    from sklearn.linear_model import LogisticRegression
    splits, (Ftr, ytr), (Fva, yva), (Fte, yte) = load()
    X, y = Ftr.numpy(), ytr.numpy()
    if oversample_to:
        rng = np.random.RandomState(SEED)
        idx = []
        counts = np.bincount(y, minlength=101)
        for c in range(101):
            have = np.where(y == c)[0]
            if len(have) == 0:
                continue
            if len(have) < oversample_to:
                idx.extend(rng.choice(have, size=oversample_to, replace=True).tolist())
            else:
                idx.extend(have.tolist())
        X, y = X[np.array(idx)], y[np.array(idx)]
    clf = LogisticRegression(max_iter=1500, C=C, class_weight=class_weight, n_jobs=1).fit(X, y)
    return clf


class FocalMLP(nn.Module):
    def __init__(self, d=512, n=101, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(hidden, n))

    def forward(self, x):
        return self.net(x)


def focal_loss(logits, y, gamma=2.0, weight=None):
    logp = F.log_softmax(logits, dim=1)
    p = logp.exp()
    ce = F.nll_loss(logp, y, weight=weight, reduction="none")
    pt = p.gather(1, y[:, None]).squeeze(1)
    return ((1 - pt) ** gamma * ce).mean()


def train_focal(gamma, weight=None, epochs=30, hidden=256, lr=1e-3):
    splits, (Ftr, ytr), (Fva, yva), (Fte, yte) = load()
    torch.manual_seed(SEED)
    model = FocalMLP(hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr))
        for i in range(0, len(ytr), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            loss = focal_loss(model(Ftr[b]), ytr[b], gamma=gamma, weight=weight)
            loss.backward()
            opt.step()
    return model


def evaluate(name, predict, yva, yte, rare, extra=None):
    pv, pt = predict()
    out = {"val_accuracy": round(float((pv == yva.numpy()).mean()), 4),
           "val_macro_f1": round(macro_f1(pv, yva.numpy()), 4),
           "test_accuracy": round(float((pt == yte.numpy()).mean()), 4),
           "test_macro_f1": round(macro_f1(pt, yte.numpy()), 4),
           "test_rare25_recall": round(rare_recall(pt, yte.numpy(), rare), 4)}
    if extra:
        out.update(extra)
    save(name, out)


def stage_methods():
    splits, (Ftr, ytr), (Fva, yva), (Fte, yte) = load()
    R = json.load(open(os.path.join(HERE, "results.json")))
    rare = R["data"]["rarest_25_classes"]
    t0 = time.time()

    # --- selection on validation: plain vs class-weighted, C in {0.1, 1} ---
    grid = []
    for cw in (None, "balanced"):
        for C in (0.1, 1.0):
            clf = logreg_run(C, cw)
            pv = clf.predict(Fva.numpy())
            grid.append({"class_weight": cw or "none", "C": C,
                         "val_accuracy": round(float((pv == yva.numpy()).mean()), 4),
                         "val_macro_f1": round(macro_f1(pv, yva.numpy()), 4)})
    save("logreg_grid", {"grid": grid, "wall": round(time.time() - t0, 1)})
    print("grid", grid, flush=True)

    # plain: best accuracy on validation
    best_plain = max([g for g in grid if g["class_weight"] == "none"], key=lambda g: g["val_accuracy"])
    clf = logreg_run(best_plain["C"], None)
    evaluate("plain_logreg", lambda: (clf.predict(Fva.numpy()), clf.predict(Fte.numpy())),
             yva, yte, rare, {"config": best_plain})

    # weighted: best macro F1 on validation
    best_w = max([g for g in grid if g["class_weight"] == "balanced"], key=lambda g: g["val_macro_f1"])
    clf = logreg_run(best_w["C"], "balanced")
    evaluate("weighted_logreg", lambda: (clf.predict(Fva.numpy()), clf.predict(Fte.numpy())),
             yva, yte, rare, {"config": best_w})

    # oversampling to the median class size, C from the plain winner
    median = R["data"]["median_per_class"]
    clf = logreg_run(best_plain["C"], None, oversample_to=median)
    evaluate("oversampled_logreg", lambda: (clf.predict(Fva.numpy()), clf.predict(Fte.numpy())),
             yva, yte, rare, {"oversample_to": median, "C": best_plain["C"]})

    # focal loss, gamma chosen on validation macro F1
    focal_grid = []
    best = None
    for gamma in (0.0, 2.0):
        model = train_focal(gamma)
        model.eval()
        with torch.no_grad():
            pv = model(Fva).argmax(1).numpy()
        rec = {"gamma": gamma, "val_accuracy": round(float((pv == yva.numpy()).mean()), 4),
               "val_macro_f1": round(macro_f1(pv, yva.numpy()), 4)}
        focal_grid.append(rec)
        if best is None or rec["val_macro_f1"] > best["val_macro_f1"]:
            best = rec
    save("focal_grid", {"grid": focal_grid, "best": best, "wall": round(time.time() - t0, 1)})
    model = train_focal(best["gamma"])
    model.eval()
    with torch.no_grad():
        pv = model(Fva).argmax(1).numpy()
        pt = model(Fte).argmax(1).numpy()
    evaluate("focal_mlp", lambda: (pv, pt), yva, yte, rare, {"config": best})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "methods", "all"])
    a = ap.parse_args()
    if a.stage == "data":
        stage_data()
    elif a.stage == "methods":
        stage_methods()
    else:
        stage_data()
        stage_methods()
