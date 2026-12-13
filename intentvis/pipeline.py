"""Deterministic helpers shared by the E1-E3 agents: DataContext (facts computed from the data and the spec),
grounding of the intent step's target predicate onto data rows, and the data-fidelity check. No LLM calls here."""
from __future__ import annotations

import json
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel

from intentvis.render.spec_io import strip_data


def _chart_kind(spec: dict) -> str:
    marks = []

    def walk(n):
        if isinstance(n, dict):
            if "mark" in n:
                m = n["mark"]
                marks.append(m if isinstance(m, str) else m.get("type"))
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    walk(spec)
    if "rule" in marks and ("circle" in marks or "point" in marks):
        return "nodelink"
    for k in ("circle", "point", "line", "bar"):
        if k in marks:
            return {"circle": "scatter", "point": "scatter"}.get(k, k)
    return "other"


def _view(spec: dict) -> dict:
    """The unit view carrying the main x/y encoding (last layer for node-link = nodes)."""
    if "layer" in spec:
        return spec["layer"][-1]
    return spec


def _unit_views(spec: dict, inherited: dict | None = None) -> list[dict]:
    """Every unit view (layer or concatenated panel) with the encoding it inherits from the views above it."""
    enc = {**(inherited or {}), **spec.get("encoding", {})}
    kids = [k for key in ("layer", "hconcat", "vconcat", "concat") for k in spec.get(key, [])]
    if not kids:
        return [{"encoding": enc}]
    return [v for k in kids for v in _unit_views(k, enc)]


def _censor(s: pd.Series) -> dict | None:
    """A pile-up of identical values at the max (or min) boundary: clipped / top-coded data."""
    s = s.dropna()
    if s.empty or not pd.api.types.is_numeric_dtype(s):
        return None
    vc = s.value_counts()
    for side, v in (("max", s.max()), ("min", s.min())):
        n = int(vc.get(v, 0))
        rest = vc.drop(v)
        neighbour = rest[(rest.index < v) if side == "max" else (rest.index > v)]
        near = neighbour.sort_index(ascending=(side == "min")).head(5) if len(neighbour) else neighbour
        if n >= 50 and (near.empty or n > 5 * near.max()):
            return {"side": side, "value": float(v), "n_rows": n}
    return None


def build_context(task) -> dict:
    df, meta, spec = task.df, task.dataset_meta.get("fields", {}), task.spec
    kind = _chart_kind(spec)
    enc = _view(spec).get("encoding", {})
    ctx: dict = {"chart_kind": kind, "n_rows": int(len(df)), "fields": {}, "plotted": {}, "diagnosis": []}
    for c in df.columns:
        m, s = meta.get(c, {}), df[c]
        f = {"role": m.get("role"), "dtype": str(s.dtype)}
        if m.get("description"):
            f["description"] = m["description"]
        for k in ("may_jitter", "may_rescale", "may_aggregate"):
            if k in m:
                f[k] = m[k]
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            f["range"] = [round(float(s.min()), 4), round(float(s.max()), 4)]
        elif s.notna().any():
            vc = s.astype(str).value_counts()
            f["n_unique"] = int(len(vc))
            f["values" if len(vc) <= 30 else "top_values"] = vc.index[:30].tolist()
        ctx["fields"][c] = f
    ctx["encodings"] = {ch: {k: e.get(k) for k in ("field", "type", "timeUnit", "aggregate") if e.get(k) is not None}
                        for ch, e in enc.items() if isinstance(e, dict) and e.get("field")}
    for ch in ("x", "y"):
        e = enc.get(ch, {})
        fld = e.get("field")
        if not fld:
            continue
        m = meta.get(fld, {})
        sem = "layout" if m.get("role") == "layout" else "value"
        p = {"field": fld, "position_encodes": sem, "scale": (e.get("scale") or {}).get("type", "linear")}
        if fld in df.columns and pd.api.types.is_numeric_dtype(df[fld]) and sem == "value":
            s = df[fld].dropna()
            q01, q50, q99 = s.quantile([0.01, 0.5, 0.99])
            p["integer_valued"] = bool((s % 1 == 0).all())
            p["skewed"] = bool(s.min() > 0 and (q99 - q50) > 3 * max(q50 - q01, 1e-9))
            cen = _censor(s)
            if cen:
                p["censored"] = cen
                ctx["diagnosis"].append(f"{fld}: {cen['n_rows']} rows piled up exactly at the {cen['side']} value "
                                        f"{cen['value']:g} -> clipped/top-coded; moving them would misstate values")
        ctx["plotted"][ch] = p
    if kind == "scatter" and {"x", "y"} <= set(ctx["plotted"]):
        x, y = ctx["plotted"]["x"]["field"], ctx["plotted"]["y"]["field"]
        share = float(df.duplicated(subset=[x, y], keep=False).mean())
        ctx["exact_overlap_share"] = round(share, 4)
        if share > 0.05:
            ctx["diagnosis"].append(f"{share:.0%} of rows share exactly the same (x, y) with another row")
    sem = {p["position_encodes"] for p in ctx["plotted"].values()}
    ctx["position_semantics"] = "layout" if sem == {"layout"} else "value"
    if kind == "nodelink":
        ctx["diagnosis"].append(f"node overlap share (current layout): {_node_overlap(task.df, spec):.0%}")
    return ctx


class Target(BaseModel):
    kind: Literal["none", "rows"]
    field: str | None = None
    op: Literal["in", "eq", "ge", "le", "between", "top_k", "month_in", "isolated"] | None = None
    values: list[str] | None = None
    k: int | None = None
    by: str | None = None  # isolated only: the other plotted field (x); `field` is y


def _num(v: str) -> float:
    return float(str(v).replace(",", ""))


def ground(target: Target, df: pd.DataFrame) -> pd.Series:
    """Evaluate the LLM's predicate on the data (the engine, not the LLM, decides which rows)."""
    if target.kind == "none" or not target.field or target.field not in df.columns:
        return pd.Series(False, index=df.index)
    s, vals = df[target.field], target.values or []
    op = target.op
    if op in ("in", "eq"):
        return s.astype(str).isin([str(v) for v in vals]) if not pd.api.types.is_numeric_dtype(s) else s.isin([_num(v) for v in vals])
    if op == "ge":
        return s >= _num(vals[0])
    if op == "le":
        return s <= _num(vals[0])
    if op == "between":
        lo, hi = sorted(_num(v) for v in vals[:2])
        return s.between(lo, hi)
    if op == "top_k":
        k = target.k or 10
        return df.index.isin(s.nlargest(k).index)
    if op == "isolated":  # the k points most isolated in the plot of (by, field): distance to the 10th nearest neighbour
        if not target.by or target.by not in df.columns:
            return pd.Series(False, index=df.index)
        from scipy.spatial import cKDTree
        xy = df[[target.by, target.field]].apply(pd.to_numeric, errors="coerce")
        ok = xy.notna().all(axis=1).to_numpy()
        pts = ((xy - xy.min()) / (xy.max() - xy.min()).replace(0, 1)).to_numpy()[ok]
        score = cKDTree(pts).query(pts, k=min(11, len(pts)))[0][:, -1]
        pick = np.zeros(len(df), bool)
        pick[np.flatnonzero(ok)[np.argsort(-score)[: target.k or 10]]] = True
        return pd.Series(pick, index=df.index)
    if op == "month_in":
        return pd.to_datetime(s, errors="coerce").dt.month.isin([int(_num(v)) for v in vals])
    return pd.Series(False, index=df.index)


def context_text(task, ctx: dict) -> str:
    return "\n\n".join([
        f"USER REQUEST:\n{task.meta['request']}",
        "CURRENT VEGA-LITE SPEC (data rows attached by the system):\n" + json.dumps(strip_data(task.spec), indent=1),
        "DATA CONTEXT (deterministic):\n" + yaml.safe_dump(ctx, sort_keys=False, allow_unicode=True, width=120),
    ])


def _node_positions(df, spec) -> pd.DataFrame:
    n = df[df.kind == "node"].set_index("id")[["x", "y"]].copy()
    v = _view(spec)
    for t in v.get("transform", []):
        if "lookup" in t and isinstance(t["from"].get("data", {}).get("values"), list):
            lk = pd.DataFrame(t["from"]["data"]["values"]).set_index("id")
            n[["x", "y"]] = lk.loc[n.index, t["from"]["fields"]].to_numpy()
    return n


def _node_overlap(df, spec) -> float:
    from scipy.spatial import cKDTree

    n = _node_positions(df, spec)
    v = _view(spec)
    w = spec.get("width", 500)
    dom = v["encoding"]["x"]["scale"]["domain"]
    r = np.sqrt((v.get("mark", {}) or {}).get("size", 150)) / 2
    xy = n[["x", "y"]].to_numpy() * (w / (dom[1] - dom[0]))
    d, _ = cKDTree(xy).query(xy, k=2)
    return float(np.mean(d[:, 1] < 2 * r))


def check_fidelity(before: dict, after: dict, ctx: dict) -> dict:
    """Value positions must still read the original fields; no rows dropped; reversed axes kept."""
    issues = []
    if ctx["position_semantics"] == "value":
        bv = _view(before).get("encoding", {})
        views = [v["encoding"] for v in _unit_views(after)]   # a position field is kept if ANY panel/layer still encodes it
        for ch in ("x", "y"):
            if ch in bv and not any(v.get(ch, {}).get("field") == bv[ch].get("field") for v in views):
                issues.append(f"{ch} no longer encodes {bv[ch].get('field')}")
            if (bv.get(ch, {}).get("scale") or {}).get("reverse") and not any((v.get(ch, {}).get("scale") or {}).get("reverse") for v in views):
                issues.append(f"{ch} reverse removed")
    if any(k in t for t in after.get("transform", []) for k in ("filter", "sample")):
        issues.append("rows dropped at top level")
    return {"name": "fidelity", "status": "FAIL" if issues else "PASS", "detail": issues}
