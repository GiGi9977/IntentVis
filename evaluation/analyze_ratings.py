"""Turn the downloaded rating CSV(s) into condition results.

  .venv/bin/python -m evaluation.analyze_ratings outputs/rating/key.json outputs/rating/ratings_*.csv

Reports per condition: mean intent / visual score, share faithful, share acceptable; and paired differences
(E2 - E1: effect of intent inference, E3 - E2: effect of retrieved guidelines) over items with a bootstrap 95% interval
and the number of items where each condition wins. Several raters are averaged per item first. Descriptive only:
with a handful of items the intervals are wide, report them as such.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("ratings", nargs="+")
    a = ap.parse_args()
    key = json.load(open(a.key))
    df = pd.concat([pd.read_csv(p) for p in a.ratings], ignore_index=True)
    df["condition"] = [key[i]["labels"][l] for i, l in zip(df["item"], df["label"])]
    df["task"] = df["item"].map(lambda i: key[i]["task"])
    for c in ("faithful", "acceptable"):
        df[c] = df[c].map({"yes": 1.0, "no": 0.0})
    for c in ("intent", "visual"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    per_item = df.groupby(["item", "task", "condition"])[["intent", "visual", "faithful", "acceptable"]].mean().reset_index()
    print("Per condition (mean over items):\n", per_item.groupby("condition")[["intent", "visual", "faithful", "acceptable"]].mean().round(2), "\n")
    rng = np.random.default_rng(0)
    for hi, lo, name in (("E2", "E1", "intent inference"), ("E3", "E2", "retrieved guidelines")):
        for m in ("intent", "visual", "acceptable"):
            w = per_item.pivot(index="item", columns="condition", values=m).dropna(subset=[hi, lo])
            d = (w[hi] - w[lo]).to_numpy()
            if len(d) == 0:
                continue
            boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
            print(f"{hi} - {lo} ({name}) {m:10s}: mean diff {d.mean():+.2f}  95% CI [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]"
                  f"  wins/ties/losses {int((d > 0).sum())}/{int((d == 0).sum())}/{int((d < 0).sum())}  (n={len(d)} items)")
    print("\nPer task, intent score:\n", per_item.pivot_table(index="task", columns="condition", values="intent").round(2))


if __name__ == "__main__":
    main()
