"""Evaluate a tissue-piece counter on the validation split and print a validation score.

    python -m src.evaluate                       # baseline on data/synthetic, split=val
    python -m src.evaluate --split test --show-worst 10
    python -m src.evaluate --method watershed

Score = exact-count accuracy. Also reports MAE, within-1 accuracy, signed bias (under-counting
is the dangerous direction: a missed piece = lost tissue), a confusion matrix, and the worst cases.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import baseline, watershed

METHODS = {"baseline": baseline.count_pieces, "watershed": watershed.count_pieces}


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {
        "n": len(y_true),
        "exact_acc": float(np.mean(err == 0)),
        "within1_acc": float(np.mean(np.abs(err) <= 1)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),                  # < 0 means under-counting
        "under_rate": float(np.mean(err < 0)),
        "over_rate": float(np.mean(err > 0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--split", default="val")
    ap.add_argument("--show-worst", type=int, default=8)
    ap.add_argument("--method", choices=sorted(METHODS), default="baseline")
    args = ap.parse_args()

    root = Path(args.data)
    df = pd.read_csv(root / "labels.csv")
    df = df[df.split == args.split].reset_index(drop=True)
    count_pieces = METHODS[args.method]
    df["pred"] = [count_pieces(root / "images" / args.split / f"{i}.jpg") for i in df.id]
    df["err"] = df.pred - df["count"]

    m = metrics(df["count"].to_numpy(), df.pred.to_numpy())
    print(f"split={args.split}  n={m['n']}")
    print(f"exact {m['exact_acc']:.3f} | within±1 {m['within1_acc']:.3f} | MAE {m['mae']:.3f} | "
          f"RMSE {m['rmse']:.3f} | bias {m['bias']:+.3f} (under {m['under_rate']:.2f} / over {m['over_rate']:.2f})")

    print("\nconfusion (rows = true count, cols = predicted):")
    print(pd.crosstab(df["count"], df.pred).to_string())

    print("\nexact accuracy by condition:")
    for name, mask in [("has touching pieces", df.n_touching > 0), ("has pale tissue", df.pale_present == 1),
                       ("has lint/debris", df.n_lint > 0), ("clean (none of the above)",
                       (df.n_touching == 0) & (df.pale_present == 0) & (df.n_lint == 0))]:
        sub = df[mask]
        if len(sub):
            print(f"  {name:28s} n={len(sub):4d}  exact={np.mean(sub.err == 0):.3f}  bias={sub.err.mean():+.2f}")

    worst = df.reindex(df.err.abs().sort_values(ascending=False).index).head(args.show_worst)
    print(f"\nworst {args.show_worst}:")
    print(worst[["id", "count", "pred", "err", "n_touching", "n_lint", "families"]].to_string(index=False))

    print(f"\nvalidation score (exact-count accuracy): {m['exact_acc']:.4f}")


if __name__ == "__main__":
    main()
