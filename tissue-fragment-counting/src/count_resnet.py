"""Minimal PyTorch counting model: frozen pretrained ResNet18 + small trainable head.

    python -m src.count_resnet            # train on train split, report val accuracy

The skeleton (Dataset -> DataLoader -> model -> loss -> optimizer -> loop -> eval)
is the part to know by heart for a live session.
"""
import argparse
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T

torch.set_num_threads(4)
MAX_COUNT = 8

# 1. Dataset: turns one row of labels.csv into (image tensor, count)
class CassetteDataset(Dataset):
    def __init__(self, root, split, train=False):
        df = pd.read_csv(f"{root}/labels.csv")
        self.df, self.root, self.split = df[df.split == split].reset_index(drop=True), root, split
        aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip()] if train else []
        self.tf = T.Compose([T.Resize((320, 224)), *aug, T.ToTensor(),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])  # ImageNet stats

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(f"{self.root}/images/{self.split}/{r.id}.jpg").convert("RGB")
        return self.tf(img), int(r["count"])

# 2. Model: pretrained backbone (frozen) + new head with one output per possible count
def make_model():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False                      # freeze: small data, CPU
    m.fc = nn.Linear(m.fc.in_features, MAX_COUNT + 1)  # new head is trainable
    return m

def evaluate(model, loader):
    model.eval(); preds, ys = [], []
    with torch.no_grad():                            # no gradients at eval time
        for x, y in loader:
            preds.append(model(x).argmax(1)); ys.append(y)
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return (p == y).mean(), np.abs(p - y).mean(), (p - y).mean()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    tr = DataLoader(CassetteDataset(a.data, "train", train=True), batch_size=32, shuffle=True)
    va = DataLoader(CassetteDataset(a.data, "val"), batch_size=64)
    model = make_model()
    # 3. Loss + optimizer (only the head's parameters are trained)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
    # 4. Training loop
    for ep in range(a.epochs):
        model.train(); tot = 0.0
        for x, y in tr:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        acc, mae, bias = evaluate(model, va)
        print(f"epoch {ep+1}: train loss {tot/len(tr.dataset):.3f} | val exact {acc:.3f} MAE {mae:.2f} bias {bias:+.2f}", flush=True)

if __name__ == "__main__":
    main()
