"""Grid for a chosen subset of tasks: rows = tasks, columns = original + each condition.
Titles use the right check per task type: scatter -> scene scores, network -> nodelink metrics,
line/bar -> spec-diff flags.

Run: .venv/bin/python scripts/grid_selected.py <run> <task_id> [<task_id> ...] [--out name]
Needs outputs/<run>_spec_report.csv (spec_diff_report.py) and, for network tasks,
outputs/<run>_nodelink.csv (nodelink_report.py).
"""
from __future__ import annotations

import argparse
import io
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from baselines.common import load_task
from intentvis.render.spec_io import attach_data, render

ROOT = Path(__file__).resolve().parents[1]
CONDS = ["E1", "E2", "E3"]
NAME = {"E1": "E1", "E2": "E2", "E3": "E3"}


def title_for(task, cond, run, spec_rep, nl_rep):
    ev = task.meta.get("eval", "auto")
    if ev == "nodelink":
        r = nl_rep[(nl_rep.task == task.id) & (nl_rep.cond == NAME[cond])]
        if r.empty:
            return NAME[cond]
        r = r.iloc[0]
        if pd.isna(r.get("nodes_drawn")) or r.get("nodes_drawn") == 0:   # the report could not identify nodes/edges (e.g. specs with aggregate layers)
            return f"{NAME[cond]}: metrics n/a (report could not identify the marks)"
        sil = r.get("cluster_silhouette")
        head = f"cluster separation {sil:.2f}, " if task.id.startswith(("probe15", "probe17")) and pd.notna(sil) else ""
        return (f"{NAME[cond]}: {head}node overlap {r.overlap_share:.0%}, edges attached {r.edges_attached:.0%}\n"
                f"nodes {r.nodes_drawn:.0%}, edges {r.edges_drawn:.0%}, colours {int(r.node_colours)}, moved {r.get('mean_move_pct', 0):.0f}%")
    r = spec_rep[(spec_rep.task == task.id) & (spec_rep.cond == NAME[cond])]
    if r.empty:
        return NAME[cond]
    r = r.iloc[0]
    flags = [lab for col, lab in [("drops_rows", "ROWS DROPPED"), ("values_moved_measured", "VALUES MOVED"),
                                  ("position_recomputed", "POSITION RECOMPUTED"), ("grouping_changed", "AGG CHANGED"),
                                  ("sort_added", "SORTED"), ("annotation_added", "annotation added")] if bool(r.get(col))]
    pos = r.position_changes if isinstance(r.position_changes, str) and r.position_changes else ""
    line2 = ", ".join(flags) or "no data-level change"
    return f"{NAME[cond]}: {line2}" + (f"\n{textwrap.shorten(pos, 60)}" if pos else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("tasks", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--conds", nargs="+", default=CONDS)
    a = ap.parse_args()
    run = ROOT / "runs.nosync" / a.run
    spec_rep = pd.read_csv(ROOT / "outputs" / f"{a.run}_spec_report.csv")
    nlp = ROOT / "outputs" / f"{a.run}_nodelink.csv"
    nl_rep = pd.read_csv(nlp) if nlp.exists() else pd.DataFrame(columns=["task", "cond"])
    cols = ["original"] + a.conds
    fig, axes = plt.subplots(len(a.tasks), len(cols), figsize=(4.4 * len(cols), 3.6 * len(a.tasks) + 0.3), squeeze=False)
    for i, tid in enumerate(a.tasks):
        task = load_task(ROOT / "tasks" / "dev" / tid)
        for j, c in enumerate(cols):
            ax = axes[i][j]
            ax.axis("off")
            if c == "original":
                png, _ = render(attach_data(task.spec, task.df))
                img = Image.open(io.BytesIO(png))
                title = f"{tid}\n" + textwrap.fill(f"“{task.meta['request']}”", 55)
            else:
                p = run / c / tid / f"seed{a.seed}" / "chart.png"
                if not p.exists():
                    ax.text(0.5, 0.5, "missing", ha="center")
                    continue
                img = Image.open(p)
                title = title_for(task, c, run, spec_rep, nl_rep)
            ax.imshow(img)
            ax.set_title(title, fontsize=8)
    fig.tight_layout()
    out = ROOT / "outputs" / f"{a.out or a.run + '_selected'}_grid.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
