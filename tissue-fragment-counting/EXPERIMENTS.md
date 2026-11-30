# Experiments log and approach guide

Everything tried so far on the tissue-piece counting problem, what each result taught us, and a
step-by-step way to approach the problem (or a new variant of it) from scratch.

All numbers are on the synthetic data from `src/generate.py` (600 train / 150 val / 150 test,
0–8 pieces per image). Headline metric = **exact-count accuracy**; also MAE, ±1 accuracy, and
under/over-count rates (under-counting = a lost piece, the dangerous direction).

---

## 1. The problem in short

A top-down photo of an open tissue cassette: small tissue pieces lying on a blue foam pad.
Output: **how many pieces**. The count is checked again later in the lab workflow, so a wrong
count either hides a lost piece (under-count) or flags a stray/contaminating piece (over-count).

What makes it hard:
| Difficulty | Why |
|---|---|
| Touching pieces | they form one connected region → counted as 1 |
| Pale pieces | thin, partly translucent; colour drifts toward the blue sponge |
| Dark pieces | fail a brightness rule; look like specks/shadows |
| Sponge texture ("glitter") | bright pale-blue specks from the foam pores |
| Debris / lint | small non-tissue bits that must not be counted |
| Pieces on the sponge edge | the sponge-area mask can cut them off |
| Wet halo | darker blue ring in the foam around wet tissue |

Image anatomy (see `data/real_photo_labeled.jpg`, `data/cassette_diagram.html`, local only):
plastic frame → blue sponge (R−B ≈ −76) with glitter (≈ −49) → beige tissue (≈ +39) → label strip.

---

## 2. Results at a glance (val split)

| # | Method | Exact | ±1 | MAE | Under | Over | Touching | Pale |
|---|---|---|---|---|---|---|---|---|
| 1 | Baseline, colour rule R−B>5 | 0.713 | 0.94 | 0.35 | 0.26 | 0.03 | 0.39 | 0.56 |
| 2 | Baseline, tuned R−B>10 | 0.713 | 0.97 | 0.32 | 0.25 | 0.03 | 0.44 | 0.56 |
| 3 | Watershed, eager (peaks ≥10 px apart, ≥5 px high) | 0.693 | 0.92 | 0.41 | **0.06** | 0.25 | 0.47 | 0.58 |
| 4 | **Watershed, tuned (R−B>10, 25 px, 12 px)** | **0.720** | **0.98** | **0.30** | 0.21 | 0.07 | **0.50** | **0.61** |
| 5 | Frozen ResNet18 → count (6 epochs, CPU 1.4 min) | 0.313 | – | 1.26 | – | – | – | – |

Reproduce: `python -m src.evaluate` (row 1), `python -m src.evaluate --method watershed` (row 4),
`python experiments/compare_on_val.py` (rows 1–4), `python -m src.count_resnet` (row 5).

Main takeaways:
- Classical tuning plateaus around **0.72**; each knob trades under-counts for over-counts.
- Whole-image deep learning (row 5) is the **wrong framing** for this data size: 0.31.
- Next gains must come from learning **local** decisions (per pixel / per blob), see §6.

---

## 3. Everything we tried, in order

### 3.1 Synthetic data generator (`src/generate.py`)
- Draws cassette photos with known answers: frame, sponge + pores + glitter, label, 0–8 tissue
  pieces (5 colour families), touching pieces, lint, camera effects (exposure, colour cast,
  vignetting, noise, small rotation, blur, JPEG).
- Saves image, per-piece instance mask, and `labels.csv` (count, n_touching, n_lint, families).
- **Lesson:** the first version's colours were too saturated. A baseline tuned on it looked
  great on synthetic data and failed on the real photo. Fix: **calibrate synthetic colours to
  measured real-photo statistics** (sponge, glitter fraction, tissue, frame). After calibration
  synthetic sponge (101,151,174) vs real (97,149,174); bright-speck fraction 0.071 vs 0.068.

### 3.2 Classical baseline (`src/baseline.py`)
colour rule (R−B>t and R>100) inside the sponge mask → opening → fill holes → connected
components → drop regions <150 px → count.
- Progress on val while fixing bugs: 0.467 → 0.573 → 0.613 → **0.713**.
- Bugs found on the way: sponge mask included the plastic frame (label text counted as tissue,
  0 → 12); uint8 wrap-around (97−173 = 180, so convert to int/float before subtracting).
- Real reference photo: counted correctly (2).

### 3.3 Why pieces are missed (`experiments/missed_pieces.py`)
567 pieces in val, only **12 missed entirely**: 6 too pale/bluish (R−B ≤ 5), 4 too dark (R < 100),
2 removed by cleanup. Miss rate by colour: cream/tan/pink ≈ 0–1 %, **pale 8 %, dark 8 %**.
Biggest miss: a 4,611 px pale piece with mean R−B = −8. The rest of the under-count
(~30 of ~45 missing pieces) comes from **touching pieces merging**.

### 3.4 Loosening/tightening the colour rule (`experiments/sweep_color_thresholds.py`, `merge_vs_miss.py`)
200 train images:

| Colour rule | Exact | Pieces lost to merging | Missed entirely | False regions |
|---|---|---|---|---|
| R−B > 10 | 0.825 | 18 | 21 | 4 |
| R−B > 5 | 0.780 | 37 | 11 | 2 |
| R−B > −10 | 0.590 | **98** | 7 | 2 |

**Lesson:** loosening the colour rule barely adds false pieces (the size filter removes glitter);
it mainly **bridges the gaps between pieces → more merging**. Lowering `min_red` changed little (±0.02).
A single threshold cannot both catch faint pieces and keep gaps clean.

### 3.5 Watershed (`src/watershed.py`, `experiments/sweep_watershed.py`)
distance transform → one peak per piece → priority flood from the peaks → cut at the neck.
- Figures: `experiments/watershed_steps_figure.py val_00008 7` (also `val_00092 2`).
- **Bug:** `scipy.ndimage.watershed_ift` put the cut in the wrong place (straight line through
  one piece). Replaced by an explicit 15-line priority flood. **Always check results visually.**
- Eager settings cut merges (under 0.26 → 0.06) but **over-split** long / irregular pieces
  (over 0.03 → 0.25). Tuned on train (24 combos): best R−B>10, peaks ≥25 px apart, ≥12 px high
  → train 0.835, **val 0.720**.
- **Lesson:** watershed only splits when there is a neck; with no neck it can't help, and on
  elongated pieces it over-splits. The trade-off knob is peak distance / height.

### 3.6 Deep learning, whole image (`src/count_resnet.py`)
Frozen ImageNet ResNet18 + new linear head, classes 0–8, flips as augmentation, Adam 1e-3,
6 epochs, CPU 1.4 min → **val 0.31**, MAE 1.26.
- **Lesson:** a global feature vector "sees" tissue but can't count small blobs, and 600 images
  is too little to learn counting from scratch. Not a compute problem: a GPU would not fix it.

---

## 4. How to approach the problem (step by step)

1. **Read the task files first**: README, `evaluate.py`, label format (counts only? masks? boxes?).
2. **Run the evaluation as given** and write down the score before changing anything.
3. **Look at the failures**: worst cases, confusion matrix, under vs over rate, per-condition
   accuracy. Open the images.
4. **Name the biggest failure type** (here: touching pieces merging, then pale/dark misses).
5. **Make one targeted change** and keep the evaluation identical (new `count_pieces`, same script).
6. **Tune on train, check val once, test only at the very end.**
7. **Compare in one table**: exact, ±1, MAE, under, over, per condition. Note what got worse.
8. **Decide the next step** from the new failures, not from what is fashionable.

---

## 5. Which method for which failure

| Failure | Classical fix | Learned fix |
|---|---|---|
| Touching pieces merge | watershed on the mask | U-Net with a **border** class, or per-blob "how many pieces" CNN |
| Pale / dark pieces missed | tune colour rule (trade-off with merging) | pixel classifier or small **U-Net** (uses texture/context) |
| Glitter / debris counted | size filter, opening | U-Net learns to ignore; per-blob classifier class "0 = debris" |
| Edge pieces cut | relax sponge erosion / fill from the border | U-Net doesn't need a sponge mask |
| Uncertain cases | – | **reject option**: flag for human check (e.g. classical vs learned count disagree) |

Rule of thumb: **deep learning predicts (masks, borders, per-blob counts); simple classical code
counts** (connected components, watershed).

---

## 6. Deep-learning options for this problem

Pick by the labels available:

| Labels available | First choice | Why |
|---|---|---|
| Count per image only | **Hybrid**: classical blob features (n regions, sizes, convexity, pale fraction) + small learned correction; or per-blob classifier using pseudo-labels (blobs in images where the classical count is already right = 1 piece each) | uses many local examples instead of one number per image |
| Pixel / instance masks | **Small U-Net** (pretrained encoder if possible) → watershed / connected components; add a border class for touching pieces | fixes pale/dark misses; trains in minutes on CPU at ~256 px |
| Boxes per piece | `fasterrcnn_mobilenet_v3_large_fpn` fine-tune, few epochs | handles touching natively; slow on CPU |

Explanations:
- **Pixel classifier**: per-pixel features (RGB, HSV, local mean/texture) → logistic regression /
  random forest → tissue probability. A learned replacement for the R−B rule. Seconds to train.
  Classical ML, not deep learning.
- **U-Net**: encoder shrinks the image to understand "this region is a piece", decoder grows it
  back to a full-size mask; skip connections keep edges sharp. Uses shape/texture/context, so
  pale tissue is found even when its colour is borderline. Optional 3rd class "border between
  pieces" → subtract borders → connected components.
- **Per-blob CNN**: crop each candidate blob, predict 0 (debris) / 1 / 2 / 3 pieces, sum.
  Fixes merges with no neck; uncertainty per blob gives a natural reject option.
- **Direct count (ResNet → number)**: simplest, needs only counts, but weakest here (0.31).

Training on small data + CPU: pretrained weights, freeze backbone first, augmentation (flips,
90° rotations, brightness/contrast, blur, JPEG; small hue changes only: colour is the signal),
input ~256–384 px, early stopping on val, synthetic pre-training then validate on real images,
split by case if several photos per case. Loss: cross-entropy + Dice for masks; optionally weight
under-counts higher.

---

## 7. Next steps (not done yet)

1. Pixel classifier (scikit-learn) on RGB/HSV/texture features → replace the colour rule; measure pale/dark recovery.
2. Small U-Net on synthetic masks (2 classes, then 3 with border) → connected components; compare to row 4.
3. Per-blob classifier on crops (0/1/2/3).
4. Reject option: flag images where classical and learned counts disagree; report accuracy on non-flagged images and the flag rate.
5. Add realism the generator lacks: wet halo around tissue, pieces on the sponge edge, a second sponge colour.

---

## 8. Files

| Path | What |
|---|---|
| `src/generate.py` | synthetic data generator |
| `src/baseline.py` | colour-rule + connected-components counter |
| `src/watershed.py` | baseline mask + watershed split (tuned defaults) |
| `src/count_resnet.py` | frozen ResNet18 count classifier (PyTorch training skeleton) |
| `src/evaluate.py` | metrics + report; `--method baseline|watershed` |
| `src/gallery.py` | browser gallery (photo / GT / prediction, errors only) |
| `experiments/*.py` | one-off analyses behind the numbers above (run from this folder) |
