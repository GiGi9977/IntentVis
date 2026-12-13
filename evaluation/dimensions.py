"""Evaluation dimensions, classified by WHEN THEY APPLY (chart structure), not by task.

Every dimension has an `applies(ctx)` predicate over what the charts draw and how colour is encoded, and a
`measure(ctx)` returning (value, status) with status PASS / FAIL. A dimension that does not apply is NA and
is not counted. Thresholds are provisional and ours. No LLM and no call into intentvis/verify (agent.md 2.4).

  A fidelity            rows_preserved                applies: the original draws one symbol per row
  B emphasis            emphasis_share                applies: a minority of marks is drawn differently
  C colour (ordered)    ordered_colour_monotone       applies: colour encodes a quantitative field with a known scale
  D colour (category)   categorical_colour_distinct   applies: 2-12 colour groups drawn
  E legibility          mark_overlap                  applies: 2-5000 symbols, each meant to be read individually

  .venv/bin/python -m evaluation.dimensions plan_main1 plan_main2 plan_main3 --out outputs/dimensions
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from baselines.common import load_task
from evaluation.metrics.scene import render_for_eval
from intentvis.render.spec_io import attach_data
from intentvis.solver.raster import delta_e, hex_to_rgb, srgb_to_lab

ROOT = Path(__file__).resolve().parents[1]
T = {"rows": 0.99, "emph_dE": 10.0, "mono_rho": 0.95, "l_range": 40.0, "cat_dE": 10.0, "cat_dE_cvd": 5.0,
     "overlap": 0.08, "max_individual": 5000}
DIVERGING = {"blueorange", "brownbluegreen", "purplegreen", "pinkyellowgreen", "purpleorange", "redblue", "redgrey",
             "redyellowblue", "redyellowgreen", "spectral"}
DEUTAN = np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])


@dataclass
class Ctx:
    before: object      # Rendered (evaluation.metrics.scene)
    after: object
    spec: dict          # edited spec (no data)
    ids: set            # all row ids of the table


def _lab(hexes) -> np.ndarray:
    return srgb_to_lab(np.array([hex_to_rgb(h) for h in hexes]))


def _color_encodings(node, out=None):
    out = [] if out is None else out
    if isinstance(node, dict):
        c = (node.get("encoding") or {}).get("color")
        if isinstance(c, dict):
            out.append(c)
        for v in node.values():
            _color_encodings(v, out)
    elif isinstance(node, list):
        for v in node:
            _color_encodings(v, out)
    return out


def _fill_groups(marks: pd.DataFrame) -> pd.Series:
    """Colour groups actually drawn: fill -> number of marks (groups too small to matter are dropped)."""
    f = marks["fill"].dropna().value_counts()
    return f[f >= max(3, 0.005 * len(marks))]


# ------------------------------------------------------------------ A
def a_applies(c: Ctx) -> bool:
    b = c.before.marks
    return b["marktype"].eq("symbol").any() and b["id"].notna().any()


def a_rows_preserved(c: Ctx):
    before = set(c.before.marks["id"].dropna())
    after = set(c.after.marks["id"].dropna())
    if not after and c.after.marks["marktype"].eq("symbol").any():
        return float("nan"), None, {"note": "symbols drawn but row ids not recoverable: not measured"}
    v = len(before & after) / max(len(before), 1)  # no symbols at all (e.g. binned rects) -> 0: rows are not drawn
    return v, v >= T["rows"]


# ------------------------------------------------------------------ B
def _emphasised(m: pd.DataFrame) -> pd.Series:
    """Marks drawn differently from the modal (context) look: another colour, or clearly more opaque."""
    sym = m[m.marktype.eq("symbol") & m.fill.notna()]
    key = sym["fill"] + "|" + sym["opacity"].round(1).astype(str)
    ctx_key = key.mode().iloc[0]
    cfill, cop = ctx_key.split("|")
    de = delta_e(_lab([cfill])[0], _lab(sym["fill"].tolist()))
    diff = (de >= T["emph_dE"]) | (sym["opacity"] >= 2 * float(cop))
    return diff.reindex(m.index, fill_value=False)


def b_applies(c: Ctx) -> bool:
    m = c.after.marks
    if m["fill"].notna().sum() == 0 or len(_fill_groups(m)) > 6:
        return False
    s = _emphasised(m).mean()
    return 0 < s <= 0.5


def b_emphasis_share(c: Ctx):
    """Reference-free: how much of the chart is emphasised. Few emphasised marks = a selective highlight."""
    m = c.after.marks
    e = _emphasised(m)
    n_ids = int(m.loc[e, "id"].dropna().nunique())
    return float(e.mean()), None, {"n_emphasised_marks": int(e.sum()), "n_emphasised_ids": n_ids}


# ------------------------------------------------------------------ C
def _scale_colours(enc: dict, n: int = 64):
    sc = enc.get("scale") or {}
    if "domainMid" in sc:
        return None
    if isinstance(sc.get("range"), list) and len(sc["range"]) >= 2 and all(isinstance(x, str) for x in sc["range"]):
        pts = np.array([hex_to_rgb(x) for x in sc["range"]]) if all(x.startswith("#") for x in sc["range"]) else None
        if pts is None:
            return None
        t = np.linspace(0, len(pts) - 1, n)
        return np.stack([np.interp(t, range(len(pts)), pts[:, k]) for k in range(3)], axis=1)
    name = (sc.get("scheme") if not isinstance(sc.get("scheme"), dict) else sc["scheme"].get("name")) or "blues"
    name = str(name).lower()
    if name in DIVERGING:
        return None
    for cand in (name, name.capitalize(), {"yellowgreenblue": "YlGnBu", "yelloworangered": "YlOrRd", "bluegreen": "BuGn",
                                          "greys": "Greys"}.get(name, "")):
        if cand and cand in matplotlib.colormaps:
            return np.array(matplotlib.colormaps[cand](np.linspace(0, 1, n)))[:, :3]
    return None


def _ordered_enc(spec: dict):
    for e in _color_encodings(spec):
        if e.get("type") == "quantitative" or (e.get("type") == "ordinal" and (e.get("scale") or {}).get("scheme")):
            cols = _scale_colours(e)
            if cols is not None:
                return cols
    return None


def c_applies(c: Ctx) -> bool:
    return _ordered_enc(c.spec) is not None


def c_ordered_monotone(c: Ctx):
    cols = _ordered_enc(c.spec)
    L = srgb_to_lab(cols)[:, 0]
    rho = abs(float(spearmanr(np.arange(len(L)), L)[0]))
    rng = float(L.max() - L.min())
    return rho, rho >= T["mono_rho"] and rng >= T["l_range"], {"lightness_range": round(rng, 1)}


# ------------------------------------------------------------------ D
def d_applies(c: Ctx) -> bool:
    return 2 <= len(_fill_groups(c.after.marks)) <= 12 and _ordered_enc(c.spec) is None


def _min_pair(lab: np.ndarray) -> float:
    return min(float(delta_e(lab[i], lab[j + 1:]).min()) for i, j in ((i, i) for i in range(len(lab) - 1)))


def d_categorical_distinct(c: Ctx):
    hexes = list(_fill_groups(c.after.marks).index)
    rgb = np.array([hex_to_rgb(h) for h in hexes])
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    cvd = np.clip(lin @ DEUTAN.T, 0, 1)
    cvd = np.where(cvd <= 0.0031308, cvd * 12.92, 1.055 * cvd ** (1 / 2.4) - 0.055)
    n, cn = _min_pair(srgb_to_lab(rgb)), _min_pair(srgb_to_lab(cvd))
    return n, n >= T["cat_dE"] and cn >= T["cat_dE_cvd"], {"min_dE_cvd": round(cn, 1), "n_colours": len(hexes)}


# ------------------------------------------------------------------ E
def _symbols(m: pd.DataFrame) -> pd.DataFrame:
    s = m[m.marktype.eq("symbol")]
    return s.drop_duplicates("id") if s["id"].notna().any() else s


def e_applies(c: Ctx) -> bool:
    return 2 <= len(_symbols(c.after.marks)) <= T["max_individual"]


def e_mark_overlap(c: Ctx):
    s = _symbols(c.after.marks)
    xy, r = s[["x", "y"]].to_numpy(), s["r"].to_numpy()
    tree, hit = cKDTree(xy), np.zeros(len(s), bool)
    for i, j in tree.query_pairs(2 * r.max()):
        if np.hypot(*(xy[i] - xy[j])) < r[i] + r[j]:
            hit[i] = hit[j] = True
    v = float(hit.mean())
    return v, v <= T["overlap"]


DIMS = [
    ("A", "rows_preserved", a_applies, a_rows_preserved),
    ("B", "emphasis_share", b_applies, b_emphasis_share),
    ("C", "ordered_colour_monotone", c_applies, c_ordered_monotone),
    ("D", "categorical_colour_distinct", d_applies, d_categorical_distinct),
    ("E", "mark_overlap", e_applies, e_mark_overlap),
]


def evaluate(ctx: Ctx) -> list[dict]:
    rows = []
    for cls, name, applies, measure in DIMS:
        try:
            ok = applies(ctx)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(cls=cls, dim=name, status="ERR", value=None, extra=str(e)[:80])); continue
        if not ok:
            rows.append(dict(cls=cls, dim=name, status="NA", value=None, extra="")); continue
        out = measure(ctx)
        v, passed, extra = (out + ({},))[:3] if len(out) == 2 else out
        st = "INFO" if passed is None else ("PASS" if passed else "FAIL")
        if isinstance(v, float) and np.isnan(v):
            st = "UNMEASURED"
        rows.append(dict(cls=cls, dim=name, value=None if st == "UNMEASURED" else round(float(v), 3), status=st,
                         extra=json.dumps(extra)))
    return rows


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="outputs/dimensions")
    a = ap.parse_args()
    recs, cache = [], {}
    for run in a.runs:
        for rep in sorted((ROOT / "runs.nosync" / run).glob("E*/*/seed*/spec.vl.json")):
            cond, task_id, seed = rep.parts[-4], rep.parts[-3], rep.parts[-2]
            if task_id not in cache:
                t = load_task(ROOT / "tasks" / "dev" / task_id)
                cache[task_id] = (t, render_for_eval(attach_data(t.spec, t.df)))
            t, before = cache[task_id]
            spec = json.loads(rep.read_text())
            try:
                after = render_for_eval(attach_data(spec, t.df))
                res = evaluate(Ctx(before, after, spec, set(t.df["id"].astype(str))))
            except Exception as e:  # noqa: BLE001
                print("FAILED", rep, str(e)[:100]); continue
            for r in res:
                recs.append(dict(run=run, cond=cond, task=task_id, seed=seed, **r))
            print(cond, task_id, seed, [(r["dim"][:8], r["status"]) for r in res if r["status"] != "NA"])
    df = pd.DataFrame(recs)
    df.to_csv(ROOT / f"{a.out}.csv", index=False)
    app = df[df.status.isin(["PASS", "FAIL"])]
    tab = app.groupby(["task", "dim", "cond"]).status.agg(lambda s: f"{(s == 'PASS').sum()}/{len(s)}").unstack("cond")
    (ROOT / f"{a.out}.md").write_text("pass / applicable runs (seeds)\n\n" + tab.to_string() + "\n")
    print(tab.to_string())


if __name__ == "__main__":
    main()
