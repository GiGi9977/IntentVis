"""Metrics for node-link tasks (position = layout, so moving nodes is allowed).

Per run: nodes/edges still drawn, node overlap share (nearest other node closer than the sum of
radii), edge attachment (both endpoints of an edge sit on its own two nodes), mean node
displacement vs. the original (share of plot width), and number of distinct node colours.

Run: .venv/bin/python scripts/nodelink_report.py <run_name> [--seed 0]
Writes outputs/<run_name>_nodelink.csv and prints a table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from baselines.common import load_task
from intentvis.render.spec_io import attach_data, inject_description_id, render

ROOT = Path(__file__).resolve().parents[1]
SKIP = ("axis", "legend", "title")


def marks(spec_with_data: dict):
    _, sg = render(inject_description_id(spec_with_data))
    nodes, edges, fills = [], [], []

    def walk(n, ox, oy):
        if isinstance(n, list):
            for c in n:
                walk(c, ox, oy)
            return
        if not isinstance(n, dict):
            return
        mt, role = n.get("marktype"), str(n.get("role") or "")
        if mt and role.startswith(SKIP):
            return
        if mt == "group":
            for it in n.get("items", []):
                walk(it.get("items", []), ox + it.get("x", 0), oy + it.get("y", 0))
            return
        if mt and role == "mark":
            for it in n.get("items", []):
                d = str(it.get("description") or "")
                if mt == "symbol" and d.startswith("n"):
                    nodes.append((d, ox + it.get("x", 0), oy + it.get("y", 0), np.sqrt(it.get("size", 64)) / 2))
                    fills.append(it.get("fill"))
                elif mt == "rule" and d.startswith("e"):
                    x, y = ox + it.get("x", 0), oy + it.get("y", 0)
                    edges.append((d, x, y, ox + it.get("x2", it.get("x", 0)), oy + it.get("y2", it.get("y", 0))))
            return
        for it in n.get("items", []) if isinstance(n.get("items"), list) else []:
            walk(it, ox, oy)

    walk(sg["scenegraph"], 0.0, 0.0)
    N = pd.DataFrame(nodes, columns=["id", "x", "y", "r"]).drop_duplicates("id", keep="last").set_index("id")
    E = pd.DataFrame(edges, columns=["id", "x", "y", "x2", "y2"]).drop_duplicates("id", keep="last")
    return N, E, len(set(f for f in fills if f))


def group_labels(df: pd.DataFrame) -> pd.Series | None:
    """Node group labels from the stored `region` field (None if the table has none)."""
    n = df[df.kind == "node"]
    return n.set_index("id")["region"] if "region" in n.columns else None


def metrics(N: pd.DataFrame, E: pd.DataFrame, n_nodes: int, n_edges: int, ref: pd.DataFrame | None,
            comm: pd.Series | None = None) -> dict:
    out = {"nodes_drawn": round(len(N) / n_nodes, 3), "edges_drawn": round(len(E) / n_edges, 3)}
    if comm is not None and len(N) >= 4:
        from sklearn.metrics import silhouette_score

        idx = N.index.intersection(comm.index)
        out["cluster_silhouette"] = round(float(silhouette_score(N.loc[idx, ["x", "y"]], comm[idx])), 3)
    if len(N) >= 2:
        xy = N[["x", "y"]].to_numpy()
        d, j = cKDTree(xy).query(xy, k=2)
        out["overlap_share"] = round(float(np.mean(d[:, 1] < N.r.to_numpy() + N.r.to_numpy()[j[:, 1]])), 3)
    att = []
    for _, e in E.iterrows():
        a, b = e.id[1:].split("_")
        pa, pb = N.loc[f"n{a}"] if f"n{a}" in N.index else None, N.loc[f"n{b}"] if f"n{b}" in N.index else None
        if pa is None or pb is None:
            att.append(False)
            continue
        ends = [(e.x, e.y), (e.x2, e.y2)]
        ok = any(np.hypot(ends[0][0] - p.x, ends[0][1] - p.y) < 2 and np.hypot(ends[1][0] - q.x, ends[1][1] - q.y) < 2
                 for p, q in ((pa, pb), (pb, pa)))
        att.append(ok)
    out["edges_attached"] = round(float(np.mean(att)), 3) if att else float("nan")
    if ref is not None and len(N):
        common = N.index.intersection(ref.index)
        span = max(ref.x.max() - ref.x.min(), 1)
        out["mean_move_pct"] = round(float(np.hypot(N.loc[common].x - ref.loc[common].x - (N.loc[common].x.mean() - ref.loc[common].x.mean()),
                                                     N.loc[common].y - ref.loc[common].y - (N.loc[common].y.mean() - ref.loc[common].y.mean())).mean() / span * 100), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = ROOT / "runs.nosync" / a.run
    rows = []
    tids = sorted({p.parent.parent.name for p in run.glob(f"*/*/seed{a.seed}/spec.vl.json")} |
                  {p.name for p in (ROOT / "tasks" / "dev").glob("probe1[3457]_*")})
    for tid in tids:
        task = load_task(ROOT / "tasks" / "dev" / tid)
        if task.meta.get("eval") != "nodelink":
            continue
        n_nodes, n_edges = int((task.df.kind == "node").sum()), int((task.df.kind == "edge").sum())
        comm = group_labels(task.df)
        N0, E0, c0 = marks(attach_data(task.spec, task.df))
        rows.append({"task": tid, "cond": "original", **metrics(N0, E0, n_nodes, n_edges, None, comm), "node_colours": c0})
        for cdir in sorted(run.iterdir()):
            f = cdir / tid / f"seed{a.seed}" / "spec.vl.json"
            if not f.exists():
                continue
            try:
                N, E, c = marks(attach_data(json.loads(f.read_text()), task.df))
                rows.append({"task": tid, "cond": "B′" if cdir.name == "Bp" else cdir.name,
                             **metrics(N, E, n_nodes, n_edges, N0, comm), "node_colours": c})
            except Exception as ex:
                rows.append({"task": tid, "cond": cdir.name, "error": str(ex)[:200]})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "outputs" / f"{a.run}_nodelink.csv", index=False)
    with pd.option_context("display.width", 200):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
