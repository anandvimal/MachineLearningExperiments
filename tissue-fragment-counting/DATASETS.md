# Datasets for practicing small-object counting

No public dataset of tissue-cassette photos with piece counts exists, so these are stand-ins. ★ = top picks for CPU practice.

## Few blobs on a plain background (closest in spirit)
| Dataset | What | Labels | Size | License | Link |
|---|---|---|---|---|---|
| ★ Pill counting (Roboflow) | pills on plain backgrounds | boxes → count | small | Public Domain / CC BY 4.0 | https://universe.roboflow.com/belocum/pill-counter/dataset/ · https://universe.roboflow.com/quinn-killough-gifjg/pill-count-and-locations · https://universe.roboflow.com/nupur-sheth/pill-counting-v2-gycym |
| ★ AGAR | ~18k petri-dish photos of bacterial colonies | counts / boxes | large | unconfirmed | https://agar.neurosys.com/ · paper https://arxiv.org/abs/2108.01234 |
| Aarhus leaf counting | 9,372 plant images | leaf count | medium | CC BY-SA | https://vision.eng.au.dk/leaf-counting-dataset |
| MinneApple | orchard apples | masks | medium | unconfirmed | https://github.com/nicolaihaeni/MinneApple · https://conservancy.umn.edu/handle/11299/206575 |

## Microscopy / cell counting
| Dataset | What | Labels | Size | License | Link |
|---|---|---|---|---|---|
| ★ BBBC005 | 19,200 synthetic cell images, counts 1–100 in filenames | count | 1.8 GB | CC0 | https://bbbc.broadinstitute.org/BBBC005 |
| ★ BBBC039 | 200 nuclei images, ~23k nuclei | masks | ~81 MB | CC0 | https://bbbc.broadinstitute.org/BBBC039 |
| BBBC038 / DSB2018 | Data Science Bowl nuclei | masks | medium | CC0 | https://bbbc.broadinstitute.org/BBBC038 |
| VGG synthetic cells | 200 images (Lempitsky & Zisserman) | dots | ~16 MB | academic | https://academictorrents.com/details/b32305598175bb8e03c5f350e962d772a910641c |
| LYSTO | lymphocyte patches | count per patch | 8.6 GB | CC BY 4.0 | https://lysto.grand-challenge.org/ · https://zenodo.org/record/3513571 |
| NuInsSeg | 665 H&E patches | masks | 1.6 GB | check | https://zenodo.org/records/10518968 · https://www.kaggle.com/datasets/ipateam/nuinsseg |
| MoNuSeg | H&E nuclei | masks | small | CC BY-NC-SA (challenge) | https://monuseg.grand-challenge.org/Data/ · https://huggingface.co/datasets/MedOtter/MoNuSeg |
| Lizard / CoNIC | colon nuclei with counts | masks + counts | medium | non-commercial | https://arxiv.org/abs/2111.14485 |

## Histology tissue pieces (derive counts yourself)
| Dataset | How to get fragment counts | License | Link |
|---|---|---|---|
| ★ PANDA prostate biopsies | threshold low-res thumbnails, count connected regions (download a subset; full set ~347 GB) | CC BY-SA-NC 4.0 | https://panda.grand-challenge.org/data |
| GrandQC TCGA tissue masks | count connected regions in released masks | CC BY-NC-SA 4.0 | https://zenodo.org/records/14039591 |
| PEIR Gross | 7,442 gross pathology photos (captions only, no counts) | research | https://github.com/nlpaueb/bio_image_caption |

## Generic counting benchmarks (reference only)
| Dataset | Notes | Link |
|---|---|---|
| FSC-147 | 6,135 images, 147 classes, points + boxes; ≥7 objects per image | https://github.com/cvlab-stonybrook/LearningToCountEverything · https://huggingface.co/datasets/isentropic/FSC147 |
| FSCD-LVIS | ~6.2k images | https://github.com/VinAIResearch/Counting-DETR |
| CARPK | drone parking-lot cars | https://lafi.github.io/LPN |
