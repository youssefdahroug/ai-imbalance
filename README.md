# Does class weighting actually help on imbalanced data?

Caltech-101 is naturally imbalanced: 101 object categories, 6,071 training photos, between **21 and
560 photos per class**, and 48 of the 101 classes have fewer than 40. This project measures whether
the standard fixes for that - class weights, oversampling, focal loss - actually beat a plain
classifier on the same features.

Headline: the best of them is worth **4 test photos out of 1,303**, which is smaller than the noise
of the test split. Two of the three fixes make things worse.

## Data

[Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02), downloaded through torchvision.
The dataset has no official train/test split, so `prepare.py` makes a **stratified 70/15/15 split at
seed 0**: 6,071 train / 1,303 validation / 1,303 test photos, keeping every class's proportion in
all three splits (which is why the imbalance is present in the test split too).

Features: ResNet-18 (ImageNet weights), images resized to 160x160, the 512-d penultimate vector,
one vector per photo, **nothing fine-tuned**. The question is what to do on top of fixed features.

This is the same dataset and the same feature pipeline as the earlier Day 24 project
([ai-caltech](https://github.com/youssefdahroug/ai-caltech)), reused on purpose: with the data and
the features held fixed, the only thing that changes is how the class imbalance is handled.

## Protocol

Every configuration is chosen on the **validation** split:

- logistic regression: C in {0.1, 1.0}, with and without balanced class weights
- oversampling: every class raised to the median size (41 photos), C inherited from the plain winner
- focal loss MLP (512 -> 256 -> 101, 30 epochs): gamma in {0, 2}

The test split is scored **once**, after the configuration for each method is locked. The numbers
below are that single scoring. Nothing was selected by looking at test.

## Results (test split, 1,303 photos)

| method | accuracy | macro F1 | recall on rarest 25 classes |
| --- | --- | --- | --- |
| plain logistic regression (C=0.1) | 92.71% | 0.891 | 0.848 |
| **class weights (C=0.1)** | **93.02%** | **0.893** | **0.861** |
| oversampling to 41/class (C=0.1) | 92.40% | 0.882 | 0.806 |
| focal loss MLP (gamma=2) | 91.79% | 0.876 | 0.830 |

Paired comparison, plain vs class weights on the same 1,303 test photos: **6 photos fixed, 2
broken, net +4** (+0.31 points). One standard error on a 1,303-photo split at ~93% accuracy is
about 0.7 points, so that gain is inside the noise. On the 143 test photos that belong to the
rarest 25 classes, the difference is 3 photos.

## What this shows

- With strong frozen features, imbalance was not the bottleneck: the plain classifier already got
  84.8% of the rarest classes right.
- Class weighting is free and does not hurt, but here it is not a real improvement.
- Oversampling the rare classes to the median lost 0.3 points of accuracy and 4.2 points of
  rare-class recall: duplicating 21-photo classes 2x buys variance, not signal.
- Focal loss underperformed the linear baseline, so a harder loss is not automatically the answer
  on a small, well-separated feature space.
- Caveat: one split, one seed, and a test set too small to resolve differences under about a point.
  A claim that class weights "work" would need several splits.

## Run it

```
pip install -r requirements.txt
python prepare.py          # downloads Caltech-101, builds the split, caches the features (~2 min CPU)
python imbalance.py all    # trains the four methods, writes results.json (~1 min CPU)
python make_demo.py        # renders demo.png
```

`results.json` holds every validation grid, the locked configuration and the single test scoring.

## License

MIT
