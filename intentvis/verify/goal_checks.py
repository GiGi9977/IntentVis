"""Goals and constraints measured on the RENDERED chart (any spec, incl. LLM-written).

GOALS (from intent inference; they describe the result the user needs, not the method) are measured per chart kind.
A goal for which the kind has no measure is UNVERIFIED (no revision is triggered), never judged by a measure meant for
another kind.

| chart kind | distinguishable                                                       | readable                                                |
|------------|-----------------------------------------------------------------------|---------------------------------------------------------|
| scatter    | target vs rest: colour dE; groups: colour or position; otherwise      | trend: UNVERIFIED; otherwise low saturation, or density |
|            | levels of overlap density: effective lightness levels                 | levels distinguishable                                  |
| node-link  | target vs rest; groups: colour or position AND low node overlap;      | node overlap                                            |
|            | otherwise node overlap only (FAIL if high, else UNVERIFIED)           |                                                         |
| line       | target vs rest; groups (series colours)                               | trend: vertical extent used by the lines                |
| bar        | target vs rest; groups                                                | -                                                       |
| all kinds  | disclosed: annotation marks (rule/text) present for a data-quality artefact                                          |

CONSTRAINTS (every condition, engine-added): values_preserved; context_visible (when a target exists); per kind:
scatter rows_preserved; node-link rows_preserved, edges_preserved, edges_attached, node_size_kept; line lines_preserved;
bar bars_preserved, bar_axis_zero. rows/edges/lines/bars are not checked when the user asked to aggregate.
Design constraints such as "do not truncate the axis" come from retrieved cards (E3), not from here.

The LLM chooses goals and subjects in words; measurement and thresholds are the engine's (provisional, ours).
Unmeasurable -> UNVERIFIED, never an LLM judgement (agent.md §2.8). Independent of evaluation/metrics.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

from intentvis import pipeline as P
from intentvis.render.spec_io import GROUPING_KEYS, attach_data, render
from intentvis.solver.raster import delta_e, hex_to_rgb, srgb_to_lab

PRIMITIVES = ("distinguishable", "readable", "disclosed")
PRESERVE = ("values_preserved", "rows_preserved", "context_visible")
THRESH = {  # provisional
    "salient_de": 10.0, "distinct_min_de": 10.0, "lightness_levels": 5, "silhouette": 0.5,
    "saturation": 0.25, "node_overlap": 0.08, "node_size_ratio": 0.5, "trend_span": 0.8, "line_height_use": 0.5, "context_min_opacity": 0.1,
}
SKIP_ROLES = ("axis", "legend", "title")


# ---------------------------------------------------------------- rendered chart
@dataclass
class Rendered:
    lab: np.ndarray          # plot-area pixels in CIELAB (H, W, 3)
    marks: pd.DataFrame      # id, marktype, x, y, size, fill, opacity (plot coords)
    area: tuple              # x0, y0, w, h
    sg: dict


def _rgb(c):
    if not isinstance(c, str) or not c.startswith("#"):
        return None
    try:
        return hex_to_rgb(c)
    except ValueError:
        return None


def _inject_ids(spec: dict) -> dict:
    """Tag marks with row ids per unit view; views that group rows (aggregate/bin/...) are left alone,
    so a summary layer does not prevent identifying the raw marks in another layer."""
    import copy

    s = copy.deepcopy(spec)

    collapse = GROUPING_KEYS - {"bin", "timeUnit"}  # bin/timeUnit alone keep one mark per row

    def groups(view):
        tr = view.get("transform", []) or []
        if any(set(t) & collapse for t in tr if isinstance(t, dict)):
            return True
        enc = view.get("encoding", {}) or {}
        return any(isinstance(e, dict) and e.get("aggregate") for e in enc.values())

    def walk(n):
        if not isinstance(n, dict):
            return
        if "mark" in n and not groups(n):
            n.setdefault("encoding", {}).setdefault("description", {"field": "id", "type": "nominal"})
        for k in ("layer", "hconcat", "vconcat", "concat"):
            for c in n.get(k, []) or []:
                walk(c)

    walk(s)
    return s


def render_chart(spec: dict, df: pd.DataFrame) -> Rendered:
    full = _inject_ids(attach_data(spec, df))
    png, sg = render(full)
    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float64) / 255.0
    rows, groups = [], []

    def walk(n, gx, gy, depth):
        if isinstance(n, list):
            for c in n:
                walk(c, gx, gy, depth)
            return
        if not isinstance(n, dict):
            return
        mt, role = n.get("marktype"), str(n.get("role") or "")
        if mt and role.startswith(SKIP_ROLES):
            return
        if mt == "group":
            for it in n.get("items", []):
                x, y = gx + it.get("x", 0), gy + it.get("y", 0)
                if it.get("width") and it.get("height"):
                    groups.append((depth, -(it["width"] * it["height"]), x, y, it["width"], it["height"]))
                walk(it.get("items", []), x, y, depth + 1)
            return
        if mt and role == "mark":
            for it in n.get("items", []):
                x, y = gx + it.get("x", 0), gy + it.get("y", 0)
                if mt == "rect":
                    x, y = x + it.get("width", 0) / 2, y + it.get("height", 0) / 2
                rows.append((str(it.get("description") or ""), mt, x, y, it.get("size", 64), it.get("fill") or it.get("stroke"),
                             float(it.get("opacity", 1.0)) * float(it.get("fillOpacity", it.get("strokeOpacity", 1.0)) or 1.0),
                             None if it.get("x2") is None else gx + it["x2"], None if it.get("y2") is None else gy + it["y2"]))
            return
        for it in n.get("items", []) if isinstance(n.get("items"), list) else []:
            walk(it, gx, gy, depth)

    walk(sg["scenegraph"], 0.0, 0.0, 0)
    ox, oy = sg.get("origin", [0, 0])
    _, _, gx0, gy0, w, h = min(groups) if groups else (0, 0, 0, 0, img.shape[1], img.shape[0])
    x0, y0 = int(round(ox + gx0)), int(round(oy + gy0))
    crop = img[y0:y0 + int(h), x0:x0 + int(w)]
    marks = pd.DataFrame(rows, columns=["id", "marktype", "x", "y", "size", "fill", "opacity", "x2", "y2"])
    marks["x2"], marks["y2"] = pd.to_numeric(marks["x2"], errors="coerce") - gx0, pd.to_numeric(marks["y2"], errors="coerce") - gy0
    valid = set(df["id"].astype(str))
    marks["id"] = marks["id"].where(marks["id"].isin(valid), "")  # drop Vega's automatic aria descriptions
    marks["x"] -= gx0
    marks["y"] -= gy0
    lab = srgb_to_lab(crop.reshape(-1, 3)).reshape(crop.shape) if crop.size else np.zeros((0, 0, 3))
    return Rendered(lab, marks, (x0, y0, w, h), sg)


def _ink(lab):
    L, ch = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    return ~((L > 85) & (ch < 6))


# ---------------------------------------------------------------- primitive measures
def m_salient(r: Rendered, target_ids: set[str]):
    m = r.marks[r.marks.id != ""]
    if not target_ids:
        return None, "no target resolved"
    t, o = m[m.id.isin(target_ids)], m[~m.id.isin(target_ids)]
    if t.empty:
        return 0.0, "target marks not drawn (or not identifiable)"
    if o.empty:
        return None, "no other marks to compare against"
    tl = np.array([srgb_to_lab(_rgb(c)[None])[0] for c in t.fill.dropna() if _rgb(c) is not None])
    ol = np.array([srgb_to_lab(_rgb(c)[None])[0] for c in o.fill.dropna().sample(min(len(o), 2000), random_state=0)
                   if _rgb(c) is not None])
    if not len(tl) or not len(ol):
        return None, "mark colours not readable"
    return float(delta_e(tl.mean(0)[None], np.median(ol, 0)[None])[0]), "dE between target colour and median other colour"


def m_distinguishable(r: Rendered, n_categories: int | None):
    if n_categories:  # categorical subject: enough distinct, mutually distinct colours
        fills = [c for c in r.marks.fill.dropna().unique() if _rgb(c) is not None][:50]
        labs = np.array([srgb_to_lab(_rgb(c)[None])[0] for c in fills])
        if len(labs) < min(n_categories, 10):
            return 0.0, f"{len(labs)} distinct colours for {n_categories} categories"
        d = np.linalg.norm(labs[:, None] - labs[None], axis=-1)[np.triu_indices(len(labs), 1)]
        return float(d.min()) if len(d) else 0.0, f"min dE among {len(labs)} category colours"
    ink = _ink(r.lab)
    if ink.sum() < 50:
        return 0.0, "almost nothing drawn"
    # Ordered levels are read along lightness (light -> dark), not by hue variety, so a single-hue
    # sequential ramp is not penalised and a rainbow ramp is not rewarded for its hues: count the
    # effective number of ~dE-10 lightness levels over the inked area (perplexity of the area shares):
    # low when most of the plot shows one lightness, whatever the hues.
    L = r.lab[ink][:, 0]
    p = np.histogram(L, bins=10, range=(0, 100))[0] / len(L)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum())), "effective number of lightness levels (dL=10) over the plotted area"


def m_separated(r: Rendered, groups: pd.Series):
    from sklearn.metrics import silhouette_score

    m = r.marks[r.marks.id.isin(groups.index.astype(str))].drop_duplicates("id", keep="last")
    if len(m) < 4 or groups.nunique() < 2:
        return None, "group members not identifiable among drawn marks"
    lab = groups.copy()
    lab.index = lab.index.astype(str)
    return float(silhouette_score(m[["x", "y"]], lab.loc[m.id])), "screen-space silhouette of group membership"


def m_uncluttered(r: Rendered, chart_kind: str):
    """(value, how, threshold): node-link -> share of nodes overlapping a neighbour;
    scatter -> saturated share of covered pixels. Lower is better for both."""
    pts = r.marks[r.marks.marktype == "symbol"]
    if pts.empty:
        return None, "no point marks", None
    if chart_kind == "nodelink":
        from scipy.spatial import cKDTree

        rad = np.sqrt(pts["size"].astype(float).to_numpy()) / 2
        xy = pts[["x", "y"]].to_numpy()
        d, j = cKDTree(xy).query(xy, k=2)
        return float(np.mean(d[:, 1] < rad + rad[j[:, 1]])), "share of nodes overlapping a neighbour", THRESH["node_overlap"]
    from intentvis.render.vegalite import LayerStyle, Scene
    from intentvis.solver.raster import rasterize, saturation_fraction

    sc = Scene(int(r.area[2]), int(r.area[3]), pts.x.to_numpy(), pts.y.to_numpy(), np.zeros(len(pts), int),
               [LayerStyle("m", "#4c78a8", float(pts.opacity.median()), float(pts["size"].median()))], pts.id.to_numpy())
    return saturation_fraction(rasterize(sc, 2), 0.95), "saturated share of covered pixels", THRESH["saturation"]


def m_trend_legible(r: Rendered, chart_kind: str):
    lines = r.marks[r.marks.marktype.isin(["line", "area", "trail"])]
    w, h = r.area[2], r.area[3]
    if chart_kind == "line":
        if lines.empty or not h:
            return 0.0, "no lines drawn"
        return float((lines.y.max() - lines.y.min()) / h), "share of plot height used by the lines"
    if lines.empty or not w:
        return 0.0, "no summary line/area drawn over the data"
    return float((lines.x.max() - lines.x.min()) / w), "x-extent of summary line/area / plot width"


def _spec_scales(spec):
    out = []

    def walk(n):
        if isinstance(n, dict):
            for k, v in n.items():
                if k in ("x", "y") and isinstance(v, dict) and "field" in v:
                    out.append((k, v, n))
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    walk(spec)
    return out


def m_disclosed(r: Rendered):
    ann = r.marks[r.marks.marktype.isin(["rule", "text"])]
    return (1.0 if len(ann) else 0.0), f"{len(ann)} annotation marks (rule/text) inside the plot"


# ---------------------------------------------------------------- what the chart draws (kind-free features)
def _mark_types(spec: dict) -> set[str]:
    out = set()
    for n in spec.get("layer", [spec]):
        mk = n.get("mark")
        out.add(mk.get("type") if isinstance(mk, dict) else mk)
    return out


def _structure(r: Rendered, df: pd.DataFrame, spec: dict) -> dict:
    """Counts of what is drawn, whatever the chart kind: row-level symbols (nodes for a node-link table),
    edge rules, line marks, bar positions along each axis, and the median symbol size."""
    m = r.marks[r.marks.id != ""]
    eid = set(df.loc[df.kind == "edge", "id"].astype(str)) if "kind" in df.columns else set()
    sym = m[(m.marktype == "symbol") & ~m.id.isin(eid)]
    rc = r.marks[r.marks.marktype == "rect"]  # bars sharing one position (stacked) are one bar's worth of category
    return {"symbols": int(sym.id.nunique()), "symbol_size": float(sym["size"].median()) if len(sym) else 0.0,
            "edges": int(m[(m.marktype == "rule") & m.id.isin(eid)].id.nunique()),
            "vertices": int((r.marks.marktype == "line").sum()),
            "bars": int(len(rc)) if "bar" in _mark_types(spec) else 0,
            "bars_x": int(rc.x.round().nunique()), "bars_y": int(rc.y.round().nunique())}


_BEFORE: dict = {}


def n_panels(spec: dict) -> int:
    """Separate charts in a spec: side-by-side / stacked / faceted / repeated views count one each; layers do not
    (annotations, labels and overlays are drawn on the same chart)."""
    kids = [k for key in ("hconcat", "vconcat", "concat") for k in spec.get(key, [])]
    if kids:
        return sum(n_panels(k) for k in kids)
    if "layer" in spec:
        return max((n_panels(k) for k in spec["layer"]), default=1)
    return 1 if not any(k in spec for k in ("facet", "repeat")) else 2


def _before_structure(before: dict, df: pd.DataFrame) -> dict:
    key = (json.dumps(before, sort_keys=True), len(df))
    if key not in _BEFORE:
        _BEFORE[key] = _structure(render_chart(before, df), df, before)
    return _BEFORE[key]


def m_edges_attached(r: Rendered, df: pd.DataFrame, tol: float = 3.0):
    """Share of drawn edges whose two ends sit on the drawn positions of their own two nodes."""
    if not {"src", "dst", "kind"} <= set(df.columns):
        return None, "the table has no src/dst edge fields"
    ed = df[df.kind == "edge"]
    ends = ed.set_index(ed["id"].astype(str))[["src", "dst"]]
    nodes = r.marks[(r.marks.marktype == "symbol") & (r.marks.id != "")].drop_duplicates("id", keep="last").set_index("id")[["x", "y"]]
    rules = r.marks[(r.marks.marktype == "rule") & r.marks.id.isin(ends.index)].drop_duplicates("id", keep="last")
    if rules.empty:
        return None, "no edge marks drawn"
    ok = 0
    for m in rules.itertuples():
        src, dst = ends.loc[m.id, "src"], ends.loc[m.id, "dst"]
        if src not in nodes.index or dst not in nodes.index:
            continue
        p, q = nodes.loc[src], nodes.loc[dst]
        x2, y2 = (m.x if pd.isna(m.x2) else m.x2), (m.y if pd.isna(m.y2) else m.y2)
        fwd = np.hypot(m.x - p.x, m.y - p.y) + np.hypot(x2 - q.x, y2 - q.y)
        rev = np.hypot(m.x - q.x, m.y - q.y) + np.hypot(x2 - p.x, y2 - p.y)
        ok += min(fwd, rev) < 2 * tol
    return ok / len(rules), f"{ok} of {len(rules)} drawn edges end on their own two nodes"


def m_bar_baseline(spec: dict):
    """Bars encode value by length: the quantitative axis must start at zero (linear)."""
    issues = []
    for ch, e, _ in _spec_scales(spec):
        if e.get("type") != "quantitative":
            continue
        sc = e.get("scale") or {}
        dom = [d for d in (sc.get("domain") or []) if isinstance(d, (int, float))]
        if sc.get("zero") is False or (dom and min(dom) > 0):
            issues.append(f"{ch} axis does not start at zero")
        if sc.get("type") == "log":
            issues.append(f"{ch} axis is a log scale")
    return not issues, "; ".join(issues) or "bars start at zero on a linear axis"


# ---------------------------------------------------------------- constraints (every condition)
def preservation(before: dict, after: dict, r: Rendered, df: pd.DataFrame, ctx: dict, target_ids: set[str],
                 user_asked_aggregate: bool = False, user_asked_facet: bool = False) -> list[dict]:
    """Constraints that hold whatever the request is: values and rows kept, context visible, plus the
    structure each common chart kind must keep (node-link: edges kept and attached; line: all lines kept;
    bar: all bars kept, axis from zero)."""
    out, kind = [], ctx["chart_kind"]

    def add(name, ok, detail, exempt=False):
        status = "UNVERIFIED" if exempt else ("UNVERIFIED" if ok is None else ("PASS" if ok else "FAIL"))
        out.append({"goal": name, "status": status, "detail": "not required: the user asked to aggregate" if exempt else detail})

    fid = P.check_fidelity(before, after, ctx)
    # values: a position field replaced by a derived field that moves values (calculate / random)
    calc = set()
    for t in after.get("transform", []) + [t for l in after.get("layer", []) for t in l.get("transform", [])]:
        if "calculate" in t and ("random()" in t["calculate"] or "sin(" in t["calculate"]):
            calc.add(t.get("as"))
    pos_fields = {e.get("field") for ch, e, _ in _spec_scales(after)}
    moved = bool(calc & pos_fields)
    vs = fid["status"] == "PASS" and not moved if ctx["position_semantics"] == "value" else True
    add("values_preserved", vs, "; ".join(fid["detail"] + (["position recomputed with jitter"] if moved else [])) or "positions unchanged")

    add("panels_kept", n_panels(after) <= n_panels(before),
        f"{n_panels(after)} panel(s) drawn, the original has {n_panels(before)}: edit the chart in place, do not add new charts",
        user_asked_facet)
    # Each check applies to what the ORIGINAL chart draws (its features), not to a chart-kind label.
    a, b = _structure(r, df, after), _before_structure(before, df)
    # a top-level filter is only evidence of dropped rows when the table is plain rows (a network table mixes
    # node and edge rows and is filtered to one kind on purpose)
    dropped = any("rows dropped" in d for d in fid["detail"]) and not b["edges"]
    if b["symbols"]:                            # row-level symbols (scatter points, network nodes)
        ok = a["symbols"] >= 0.99 * b["symbols"] and not dropped
        detail = (f"{a['symbols']} of {b['symbols']} row marks drawn" if a["symbols"]
                  else "individual rows replaced by an aggregated/binned view (no row-level marks left)")
        add("rows_preserved", ok, detail, user_asked_aggregate)
    if b["edges"]:                              # marks connecting two rows
        add("edges_preserved", a["edges"] >= 0.99 * b["edges"], f"{a['edges']} of {b['edges']} edges drawn", user_asked_aggregate)
        share, how = m_edges_attached(r, df)
        add("edges_attached", None if share is None else share >= 0.99, how, user_asked_aggregate)
        # a connected symbol's overlap has to be removed by moving it, not by shrinking it until barely visible
        need = THRESH["node_size_ratio"] * b["symbol_size"]
        add("node_size_kept", a["symbol_size"] >= need,
            f"median node area {a['symbol_size']:.0f} px² vs {b['symbol_size']:.0f} in the original (must stay >= {THRESH['node_size_ratio']:.0%})")
    if b["vertices"]:                           # line marks
        add("lines_preserved", a["vertices"] >= 0.99 * b["vertices"], f"{a['vertices']} of {b['vertices']} line vertices drawn", user_asked_aggregate)
    if b["bars"]:                               # bars: value read from length
        ax = "bars_x" if b["bars_x"] >= b["bars_y"] else "bars_y"   # category axis of the original
        add("bars_preserved", a[ax] >= b[ax], f"{a[ax]} of {b[ax]} bar positions drawn", user_asked_aggregate)
        ok, how = m_bar_baseline(after)
        add("bar_axis_zero", ok, how)

    if target_ids:
        others = r.marks[(r.marks.id != "") & ~r.marks.id.isin(target_ids)]
        ok = len(others) > 0 and float(others.opacity.median()) >= THRESH["context_min_opacity"]
        add("context_visible", ok, f"{len(others)} non-target marks, median opacity {others.opacity.median() if len(others) else 0:.2f}")
    return out


# ---------------------------------------------------------------- entry
def _status(ok):
    return "UNVERIFIED" if ok is None else ("PASS" if ok else "FAIL")


# ---------------------------------------------------------------- goal measures, by chart kind
# Each chart kind has its own measures; a goal that the kind has no measure for is UNVERIFIED (never judged
# by a measure meant for another kind, e.g. lightness levels belong to density on scatterplots only).
def _target_or_groups(r: Rendered, kind: str, target_ids: set[str], groups: pd.Series | None):
    """Subject-based measures every chart kind shares: a resolved target must stand out from the rest, a resolved
    grouping must be told apart (by colour or by position; on a node-link chart the nodes must also stay readable).
    Returns (value, detail, ok), or None when the intent resolved neither a target nor a grouping."""
    if target_ids:
        v, how = m_salient(r, target_ids)
        return v, how, None if v is None else v >= THRESH["salient_de"]
    if groups is not None and groups.nunique() > 1:
        vc, hc = m_distinguishable(r, int(groups.nunique()))
        vs, hs = m_separated(r, groups)
        ok = vc >= THRESH["distinct_min_de"] or (vs is not None and vs >= THRESH["silhouette"])
        how = f"colour: {hc} = {vc:.1f}; space: {hs}" + (f" = {vs:.2f}" if vs is not None else "")
        if kind == "nodelink":                       # separated groups are of no use if the nodes pile up
            vo, ho, thr = m_uncluttered(r, kind)
            ok = ok and vo is not None and vo <= thr
            how += f"; {ho} = {'n/a' if vo is None else f'{vo:.2f}'} (must be <= {thr})"
        return vc, how, ok
    return None


def _goal_scatter(p, r, ctx, task, target_ids, groups):
    if p == "distinguishable":
        res = _target_or_groups(r, "scatter", target_ids, groups)
        if res:
            return res
        v, how = m_distinguishable(r, None)          # levels of overlap density: lightness levels
        return v, how, v >= THRESH["lightness_levels"]
    if p == "readable":
        if task == "trend":
            return None, "trend readability on a scatter has no method-independent measure yet", None
        vu, hu, thr = m_uncluttered(r, "scatter")
        vd, _ = m_distinguishable(r, None)
        ok = (vu is not None and vu <= thr) or vd >= THRESH["lightness_levels"]
        return vu, f"{hu} = {vu}; density levels: {vd:.1f} lightness levels", ok
    return None, f"no '{p}' measure for scatter charts", None


def _goal_nodelink(p, r, ctx, task, target_ids, groups):
    vo, ho, thr = m_uncluttered(r, "nodelink")
    if p == "distinguishable":
        res = _target_or_groups(r, "nodelink", target_ids, groups)
        if res:
            return res
        if vo is not None and vo > thr:              # no subject resolved: only node readability is measurable
            return vo, f"{ho} = {vo:.2f} (must be <= {thr})", False
        return vo, f"{ho} is low, but no target or group was resolved, so the separation itself is not measured", None
    if p == "readable":
        if task == "trend":
            return None, "trend readability has no measure for node-link charts", None
        return vo, f"{ho} = {'n/a' if vo is None else f'{vo:.2f}'}", None if vo is None else vo <= thr
    return None, f"no '{p}' measure for node-link charts", None


def _goal_line(p, r, ctx, task, target_ids, groups):
    if p == "distinguishable":
        res = _target_or_groups(r, "line", target_ids, groups)
        return res or (None, "no target or group resolved: nothing to measure on a line chart", None)
    if p == "readable" and task == "trend":
        v, how = m_trend_legible(r, "line")
        return v, how, v >= THRESH["line_height_use"]
    return None, f"no '{p}' measure for line charts", None


def m_bars_standing_out(r: Rendered):
    """Share of bars whose colour differs (dE >= distinct_min_de) from the most common bar colour.
    0 = all bars look alike (nothing highlighted); a small share = a few bars stand out. Does not say WHICH bars."""
    rc = r.marks[r.marks.marktype == "rect"].fill.dropna()
    cols = [(c, _rgb(c)) for c in rc if _rgb(c) is not None]
    if len(cols) < 2:
        return None, "bar colours not readable"
    modal = pd.Series([c for c, _ in cols]).mode()[0]
    ml = srgb_to_lab(_rgb(modal)[None])[0]
    diff = [float(delta_e(srgb_to_lab(rgb[None])[0][None], ml[None])[0]) >= THRESH["distinct_min_de"] for _, rgb in cols]
    return float(np.mean(diff)), f"{sum(diff)} of {len(diff)} bars differ in colour from the most common bar colour"


def _goal_bar(p, r, ctx, task, target_ids, groups, subject=""):
    if p == "distinguishable":
        res = _target_or_groups(r, "bar", target_ids, groups)
        if res:
            return res
        if re.search(r"\b(vs|versus|other|rest|remaining)\b", subject.lower()):   # a contrast: a few bars must stand out
            v, how = m_bars_standing_out(r)
            return v, how, None if v is None else (0 < v <= 0.5)
        return None, "no target or group resolved: nothing to measure on a bar chart", None
    return None, f"no '{p}' measure for bar charts", None


def _has_quantitative_colour(spec: dict) -> bool:
    def walk(n):
        if isinstance(n, dict):
            c = n.get("encoding", {}).get("color") if isinstance(n.get("encoding"), dict) else None
            if isinstance(c, dict) and c.get("type") == "quantitative":
                return True
            return any(walk(v) for v in n.values())
        if isinstance(n, list):
            return any(walk(v) for v in n)
        return False
    return walk(spec)


def _goal_colour_filled(p, r, ctx, task, target_ids, groups, spec=None):
    """Any chart whose marks tile the plot with a colour-encoded quantity (heatmap, filled map): the differences
    between marks are read from colour, so the plot must show enough distinguishable lightness levels."""
    if not _has_quantitative_colour(spec or {}):
        return None, f"no measure for '{p}' on a chart without a colour-encoded quantity", None
    v, how = m_distinguishable(r, None)
    return v, how, v >= THRESH["lightness_levels"]


GOAL_MEASURES = {"scatter": _goal_scatter, "nodelink": _goal_nodelink, "line": _goal_line, "bar": _goal_bar}


def check_goals(goals: list[dict], before: dict, after: dict, df: pd.DataFrame, ctx: dict,
                target_mask: pd.Series, groups: pd.Series | None, task: str | None = None,
                explicit_method: str | None = None) -> list[dict]:
    """goals: [{"primitive": distinguishable|readable|disclosed, "subject": ...}] from intent inference
    (empty for an agent without intent inference: then only the constraints are reported)."""
    r = render_chart(after, df)
    target_ids = set(df.loc[target_mask, "id"].astype(str)) if target_mask is not None and target_mask.any() else set()
    kind, out = ctx["chart_kind"], []
    for g in goals:
        p, subj = g["primitive"], g.get("subject", "")
        if p == "disclosed":                         # data-quality artefacts: same for every chart kind
            v, how = m_disclosed(r)
            ok = v >= 1.0
        elif kind in GOAL_MEASURES:
            extra = {"subject": subj} if kind == "bar" else {}
            v, how, ok = GOAL_MEASURES[kind](p, r, ctx, task, target_ids, groups, **extra)
        else:
            v, how, ok = _goal_colour_filled(p, r, ctx, task, target_ids, groups, spec=after)
        out.append({"goal": f"{p}({subj})", "value": None if v is None else round(float(v), 3), "status": _status(ok), "detail": how})
    return out + preservation(before, after, r, df, ctx, target_ids, user_asked_aggregate=(explicit_method == "aggregate"),
                                  user_asked_facet=(explicit_method == "facet"))
