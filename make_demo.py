"""Render the 1280x860 dark demo card for Day 27 from results.json."""
import json
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results.json"))
BG, FG, DIM = "#0d1117", "#c9d1d9", "#8b949e"
plt.rcParams.update({"font.family": "DejaVu Sans Mono", "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": "#30363d"})


def pct(x):
    return str(Decimal(repr(round(x * 100, 4))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)
fig.text(0.045, 0.945, "DAY 27  |  93.0% ON 101 IMBALANCED CLASSES, +4 PHOTOS OF HELP",
         fontsize=23, weight="bold", color="#ffffff")
fig.text(0.045, 0.897, "Caltech-101 - 6,071 photos, 21 to 560 per class, everything chosen on validation, test scored once",
         fontsize=11.5, color=DIM)

# ---- left: training photos per class, sorted ----
ax = fig.add_axes([0.045, 0.175, 0.42, 0.63])
ax.set_facecolor(BG)
counts = np.array(R["class_counts_sorted"])
ax.bar(np.arange(len(counts)), counts, color="#2f81f7", width=1.0)
ax.set_title("training photos per class (101 classes, sorted)", fontsize=11, color=FG, loc="left", pad=8)
ax.set_xlabel("class rank", fontsize=10)
ax.set_ylabel("photos", fontsize=10)
ax.set_xlim(-1, len(counts))
ax.grid(axis="y", color="#21262d", lw=0.8)
ax.set_axisbelow(True)
ax.annotate(f"smallest: {counts[0]}", xy=(0, counts[0]), xytext=(8, counts[0] + 45),
            fontsize=10, color="#f0883e",
            arrowprops=dict(arrowstyle="-", color="#f0883e", lw=1))
ax.annotate(f"largest: {counts[-1]}", xy=(len(counts) - 1, counts[-1]), xytext=(len(counts) - 42, counts[-1] - 40),
            fontsize=10, color="#f0883e",
            arrowprops=dict(arrowstyle="-", color="#f0883e", lw=1))

# ---- right: results table ----
rows = [
    ("plain logreg", "plain_logreg", "#484f58"),
    ("class weights", "weighted_logreg", "#3fb950"),
    ("oversampling", "oversampled_logreg", "#484f58"),
    ("focal loss (MLP)", "focal_mlp", "#484f58"),
]
x0, y0, dy = 0.515, 0.735, 0.085
fig.text(x0, 0.815, "TEST SPLIT, 1,303 PHOTOS, SCORED ONCE", fontsize=11, color=DIM)
fig.text(x0, y0 + dy * 0.55, "method", fontsize=10.5, color=DIM)
fig.text(x0 + 0.175, y0 + dy * 0.55, "acc", fontsize=10.5, color=DIM)
fig.text(x0 + 0.245, y0 + dy * 0.55, "macro F1", fontsize=10.5, color=DIM)
fig.text(x0 + 0.345, y0 + dy * 0.55, "rare-25 recall", fontsize=10.5, color=DIM)
for i, (label, key, col) in enumerate(rows):
    y = y0 - i * dy
    r = R[key]
    fig.text(x0, y, label, fontsize=12, color="#ffffff" if key == "weighted_logreg" else FG)
    fig.text(x0 + 0.175, y, pct(r["test_accuracy"]), fontsize=12, color=col if col != "#484f58" else FG)
    fig.text(x0 + 0.245, y, pct(r["test_macro_f1"]), fontsize=12, color=FG)
    fig.text(x0 + 0.345, y, pct(r["test_rare25_recall"]), fontsize=12, color=FG)

P = R["paired"]
fig.text(x0, 0.300, "rarest 25 classes: 21-33 training photos each,", fontsize=10.5, color=DIM)
fig.text(x0, 0.265, "143 of the 1,303 test photos", fontsize=10.5, color=DIM)
fig.text(x0, 0.205, f"class weights: {P['weighted_only_right']} photos fixed, {P['plain_only_right']} broken, net +{P['weighted_only_right'] - P['plain_only_right']}",
         fontsize=10.5, color="#f0883e")
fig.text(x0, 0.170, f"test-split noise is {P['sigma_pp']:.1f} pt, so +0.3 pt is not a win", fontsize=10.5, color="#f0883e")

fig.text(0.045, 0.075, "Protocol: validation split chose C, gamma and the oversampling target for each method;", fontsize=10, color=DIM)
fig.text(0.045, 0.043, "test scored once after locking. Features: frozen ResNet-18, 160x160, 512-d.", fontsize=10, color=DIM)
fig.text(0.955, 0.043, "github.com/youssefdahroug/ai-imbalance", fontsize=10, color="#2f81f7", ha="right")

fig.savefig("demo.png", facecolor=BG)
print("wrote demo.png")
