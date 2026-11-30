# Tissue piece counting (synthetic cassettes)

Count tissue pieces lying on the foam sponge of a histology cassette, from a top-down photo.
Labs record how many pieces go into each cassette and re-check that number later; a miscount
means lost tissue (under-count) or contamination (over-count).

There is no public dataset of cassette photos, so `src/generate.py` renders realistic ones
with exact labels.

```
source ../.venv/bin/activate
python -m src.generate          # data/synthetic: 600 train / 150 val / 150 test (~2 min, ~130 MB)
python -m src.evaluate          # baseline on val -> prints "validation score"
python -m src.evaluate --split test --show-worst 15
python -m src.evaluate --method watershed   # tuned watershed variant (see EXPERIMENTS.md)
python -m src.gallery --n 24 && open data/gallery/index.html   # real vs synthetic, GT and baseline overlays
```

## What the generator renders
- 600×840 portrait photo: dark bench, light-blue plastic frame, blue foam sponge with glitter
  highlights and dark specks, slot, printed label (case / block text + 2D barcode).
- 0–8 tissue pieces: irregular smooth blobs, some elongated (biopsy cores), 250–6000 px,
  5 colour families (`cream`, `tan`, `pink`, `dark`, and low-contrast `pale`), rim shading,
  translucent edges, shadows, wet glints.
- Hard cases on purpose: **touching pieces** (1–2 px apart), **pale tissue**,
  **lint/debris** (<80 px, must not be counted).
- Camera: lighting gradient, colour cast, ±4° rotation, shift, blur, noise, JPEG quality 80–95.

## Files
| Path | |
|---|---|
| `data/synthetic/images/<split>/<id>.jpg` | photos |
| `data/synthetic/masks/<split>/<id>.png` | instance masks (0 = background, k = piece k) → also usable for segmentation / detection |
| `data/synthetic/labels.csv` | `id, split, seed, count, n_lint, n_touching, families, pale_present` |
| `src/baseline.py` | colour threshold → morphology → connected components → size filter |
| `src/evaluate.py` | exact accuracy (the score), ±1 accuracy, MAE, RMSE, signed bias, confusion matrix, accuracy per condition, worst cases |

## Metrics: why these
- **Exact accuracy** is what a lab cares about: the count either matches the log or it doesn't.
- **Signed bias / under-rate**: under-counting hides lost tissue, so it is the dangerous direction.
- **Per-condition accuracy** (touching / pale / lint / clean) shows *where* a model fails —
  look at failures before trusting a number.

## Ideas to beat the baseline
1. Tune thresholds on **train**, never on val (grid search over `BaselineParams`).
2. Watershed on the distance transform to split touching pieces.
3. Learned pixel classifier (tiny U-Net on the masks) → connected components.
4. Torchvision Mask R-CNN (see `third_party/torchvision-tutorial`) → count instances.
5. Direct count classifier: frozen ResNet18 features → 0–8 classes / ordinal head, k-fold CV.
   First try (`python -m src.count_resnet`, 6 epochs, ~1.5 min CPU): val exact 0.31 vs 0.71 for the baseline,
   so whole-image counting is the wrong framing here; per-pixel (U-Net) or per-blob models are next.
6. Reject option: flag low-confidence images for human review instead of guessing.

## Folder layout
| Path | In git? | |
|---|---|---|
| `src/` | yes | generator, baseline, watershed, evaluation, gallery, ResNet18 count model |
| `EXPERIMENTS.md` | yes | everything tried so far, results table, and a step-by-step approach guide |
| `experiments/` | yes | one-off analysis scripts behind the numbers in EXPERIMENTS.md |
| `DATASETS.md` | yes | public datasets for practicing small-object counting, with links and licenses |
| `papers/README.md` | yes | key papers with links (PDFs kept locally only) |
| `data/` | no | generated images, masks, labels, gallery, real-vs-synthetic comparison |
| `third_party/` | no | local study copies: reference cassette photo + mask, torchvision detection tutorial |
| `notes/` | no | private prep notes: `study-plan.md`, `prep-report.md`, `research/` |
