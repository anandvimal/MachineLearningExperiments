# Papers: tissue fragment counting

PDFs are kept locally only (`*.pdf` is git-ignored); links below.

| # | Paper | Link | Local PDF |
|---|---|---|---|
| 1 | **CountPath: Automating Fragment Counting in Digital Pathology.** Vieira, Valente, Montezuma, Albuquerque, … Cardoso, Oliveira. arXiv, 2025. 3,253 slide thumbnails; YOLOv9 + ViT; 93.2% accuracy, MAE 0.084; experts agree 82–88%. | https://arxiv.org/abs/2503.10520 | `countpath_2025_arxiv_2503.10520.pdf` ✅ |
| 2 | **Automated Segmentation and Quantification of Histology Fragments for Enhanced Macroscopic Reporting.** Chaiani, Selouani, Mailhot. *Applied Sciences* 15(17):9276, 2025. Counts and sizes fragments in **cassette photos** with YOLOv8/v9 instance segmentation — the closest paper to this problem. Open access. | https://www.mdpi.com/2076-3417/15/17/9276 | download manually from browser (site blocks scripts) → save as `chaiani_2025_applsci_15_9276.pdf` |
| 3 | **Quality Control in Digital Pathology: Automatic Fragment Detection and Counting.** Albuquerque, Moreira, Cardoso et al. IEEE EMBC 2022. 1,276 colorectal biopsy images; YOLOv5 best (mAP@0.5 0.977) vs Fast R-CNN and a classical pipeline. Paywalled. | https://doi.org/10.1109/EMBC48229.2022.9871208 | needs IEEE access (library / author request) |

## Also worth skimming
- GrandQC tissue-detection QC tool, *Nature Communications* 2024 — tissue masks for TCGA.
- Ceachi et al., *Cancers* 2025 — Otsu thresholding (Dice 0.861, 0.29 s/slide CPU) vs deep GrandQC (0.924, 2.4 s): classical baselines are strong.
- Xie, Noble, Zisserman 2016 — "Microscopy cell counting with fully convolutional regression networks" (synthetic data for counting).
- CORAL / CORN ordinal regression — treat small counts (0–10) as ordered classes.
