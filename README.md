# Machine Learning Experiments

| Folder | What |
|---|---|
| [`tissue-fragment-counting/`](tissue-fragment-counting/) | Counting tissue pieces in top-down photos of histology cassettes: synthetic data generator, classical baseline, evaluation, research notes. PyTorch, CPU-only. |
| [`2019-keras-mnist-cifar10/`](2019-keras-mnist-cifar10/) | Original 2019 Keras notebooks: step-by-step MNIST (dense nets) and CIFAR-10 (CNN) experiments from *Deep Learning with Keras*. Keras 2.x, kept for reference. |

## Setup
```
uv venv --python 3.12 .venv            # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt     # torch, torchvision, numpy, pandas, scipy, pillow, matplotlib, scikit-learn, jupyter
```
