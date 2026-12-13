"""Evaluation on arbitrary Vega-Lite output, via vl-convert's scenegraph + PNG.

Independent of the pipeline's raster/verifier (agent.md §2.6). Works on whatever spec a
condition produced (extra layers, conditional colour, jitter transforms, aggregation...).

Per chart we extract every data mark (position in plot coordinates, size, colour, opacity,
row id when recoverable) and the plot-area crop of the PNG. Scores compare the edited chart
against the original ("before") chart of the same task.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from evaluation.metrics.rendered import JND, _de
from intentvis.render.spec_io import ID_FIELD, attach_data, inject_description_id, render, uses_row_changing_transform

SKIP_ROLES = ("axis", "legend", "title", "frame-title", "scope")


@dataclass
class Rendered:
    png: np.ndarray  # full image, float RGB [0,1]
    crop: np.ndarray  # plot area
    marks: pd.DataFrame  # id, x, y (plot px), r, fill, opacity, marktype
    plot_w: int
    plot_h: int
    warnings: list[str] = field(default_factory=list)


def _hex(c) -> str | None:
    if not isinstance(c, str):
        return None
    c = c.strip()
    if c.startswith("#") and len(c) in (4, 7):
        return c if len(c) == 7 else "#" + "".join(ch * 2 for ch in c[1:])
    return None


def _walk(node, ox, oy, rows, groups, warnings, depth=0):
    if isinstance(node, list):
        for n in node:
            _walk(n, ox, oy, rows, groups, warnings, depth)
        return
    if not isinstance(node, dict):
        return
    mt, role = node.get("marktype"), str(node.get("role") or "")
    if mt and role.startswith(SKIP_ROLES):
        return
    if mt == "group":
        for it in node.get("items", []):
            gx, gy = ox + it.get("x", 0), oy + it.get("y", 0)
            if it.get("width") and it.get("height"):
                groups.append((gx, gy, it["width"], it["height"], depth))
            _walk(it.get("items", []), gx, gy, rows, groups, warnings, depth + 1)
        return
    if mt and role == "mark":
        for it in node.get("items", []):
            if mt == "symbol":
                size = it.get("size", 64)
                r = np.sqrt(size) / 2
            elif mt == "rect":
                r = np.sqrt(it.get("width", 0) * it.get("height", 0) / np.pi)
            else:
                warnings.append(f"unscored marktype {mt}")
                continue
            x = ox + it.get("x", 0) + (it.get("width", 0) / 2 if mt == "rect" else 0)
            y = oy + it.get("y", 0) + (it.get("height", 0) / 2 if mt == "rect" else 0)
            fill = _hex(it.get("fill")) or _hex(it.get("stroke"))
            op = float(it.get("opacity", 1.0)) * float(it.get("fillOpacity", 1.0) if it.get("fill") else it.get("strokeOpacity", 1.0))
            rows.append((it.get("description"), x, y, r, fill, op, mt))
        return
    for it in node.get("items", []) if isinstance(node.get("items"), list) else []:
        _walk(it, ox, oy, rows, groups, warnings, depth)


def render_for_eval(spec_with_data: dict, valid_ids: set[str] | None = None) -> Rendered:
    """`valid_ids`: row ids of the attached data; descriptions that are not one of them (e.g.
    Vega's auto ARIA text when ids could not be injected) are discarded."""
    spec = inject_description_id(spec_with_data)
    if valid_ids is None:
        vals = spec_with_data.get("data", {}).get("values")
        valid_ids = {str(v.get(ID_FIELD)) for v in vals} if isinstance(vals, list) else set()
    png_b, sg = render(spec)
    png = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGB"), dtype=np.float64) / 255.0
    rows, groups, warnings = [], [], []
    _walk(sg["scenegraph"], 0.0, 0.0, rows, groups, warnings)
    ox, oy = sg.get("origin", [0, 0])
    # plot area = the largest sized group at the shallowest depth (single-view charts)
    if groups:
        gx, gy, gw, gh, _ = sorted(groups, key=lambda g: (g[4], -g[2] * g[3]))[0]
    else:
        gx, gy, gw, gh = 0, 0, spec_with_data.get("width", png.shape[1]), spec_with_data.get("height", png.shape[0])
    if len([g for g in groups if g[4] == 0]) > 1:
        warnings.append("multiple top-level views (concat/facet): crop uses the largest")
    x0, y0 = int(round(ox + gx)), int(round(oy + gy))
    crop = png[y0 : y0 + int(gh), x0 : x0 + int(gw)]
    marks = pd.DataFrame(rows, columns=["id", "x", "y", "r", "fill", "opacity", "marktype"])
    marks["id"] = marks["id"].where(marks["id"].astype(str).isin(valid_ids), None)
    if len(marks) and marks["id"].isna().all():
        warnings.append("no row ids recoverable (grouping transform or custom description)")
    marks["x"] -= gx
    marks["y"] -= gy
    return Rendered(png, crop, marks, int(gw), int(gh), sorted(set(warnings)))


# ---------------------------------------------------------------- metrics
def density_order(r: Rendered, grid_cols: int = 120, q: float = 0.75) -> float:
    m = r.marks
    if m.empty or r.crop.size == 0:
        return float("nan")
    h, w = r.crop.shape[:2]
    gx, gy = grid_cols, max(1, round(grid_cols * h / w))
    inside = (m.x >= 0) & (m.x < w) & (m.y >= 0) & (m.y < h)
    cx = (m.x[inside] / w * gx).astype(int).clip(0, gx - 1)
    cy = (m.y[inside] / h * gy).astype(int).clip(0, gy - 1)
    counts = np.bincount(cy * gx + cx, minlength=gx * gy)
    dark = 1 - r.crop.mean(-1)
    ch, cw = h // gy, w // gx
    if ch == 0 or cw == 0:
        return float("nan")
    dark = dark[: ch * gy, : cw * gx].reshape(gy, ch, gx, cw).mean((1, 3)).ravel()
    ne = counts > 0
    if ne.sum() < 3:
        return float("nan")
    sel = counts >= np.quantile(counts[ne], q)
    if np.ptp(dark[sel]) < 1e-6:
        return 0.0
    return float(spearmanr(counts[sel], dark[sel])[0])


def indistinguishable(r: Rendered, ink: float = 0.05) -> float:
    inked = (1 - r.crop.mean(-1)) > ink
    fills = [f for f in r.marks.fill.dropna().unique()][:20]
    if not inked.any() or not fills:
        return float("nan")
    pix = r.crop[inked]
    near = np.zeros(len(pix), bool)
    for f in fills:
        c = np.array([int(f[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
        near |= _de(pix, np.broadcast_to(c, pix.shape)) < JND
    return float(near.mean())


def fidelity(before: Rendered, after: Rendered, n_rows: int, rng: np.random.Generator, n_pairs: int = 200_000) -> dict:
    out: dict = {}
    b = before.marks.dropna(subset=["id"]).drop_duplicates("id", keep="last").set_index("id")
    a = after.marks.dropna(subset=["id"])
    out["after_has_row_ids"] = bool(len(a))
    out["n_marks_after"] = int(len(after.marks))
    if a.empty:
        out["rows_preserved"] = float("nan")
        return out
    dup_ids = int(a.id.duplicated().sum())
    a = a.drop_duplicates("id", keep="last").set_index("id")
    common = b.index.intersection(a.index)
    out["rows_preserved"] = round(len(common) / max(n_rows, 1), 6)
    out["duplicated_marks"] = dup_ids
    if len(common) < 3:
        return out
    idx = common if len(common) <= 50_000 else pd.Index(rng.choice(common, 50_000, replace=False))
    for ax in ("x", "y"):
        rho = spearmanr(b.loc[idx, ax], a.loc[idx, ax])[0]
        out[f"{ax}_rank_rho"] = round(float(rho), 6)
        bv, av = b.loc[idx, ax].to_numpy(), a.loc[idx, ax].to_numpy()
        i, j = rng.integers(0, len(idx), n_pairs), rng.integers(0, len(idx), n_pairs)
        db, da = bv[i] - bv[j], av[i] - av[j]
        orient = np.sign(rho) or 1.0
        untied = np.abs(db) > 1e-6
        out[f"{ax}_pair_order_violation"] = round(float(np.mean(np.sign(db[untied]) != np.sign(orient * da[untied]))), 6) if untied.any() else 0.0
        tied = ~untied
        out[f"{ax}_tie_split_share"] = round(float(np.mean(np.abs(da[tied]) > 0.5)), 6) if tied.any() else 0.0
    return out


def special_visibility(after_spec: dict, df: pd.DataFrame, after: Rendered, special_ids: list[str], min_de: float = 10.0,
                       rng: np.random.Generator | None = None) -> dict:
    rng = rng or np.random.default_rng(0)
    ids = set(map(str, special_ids))
    m = after.marks.dropna(subset=["id"])
    sm = m[m.id.astype(str).isin(ids)]
    out = {"n_special": len(ids), "n_special_drawn": int(sm.id.nunique())}
    if sm.empty:
        out.update(visible_share=0.0 if ids else float("nan"), valid=bool(len(m)))
        return out
    without = render_for_eval(attach_data(after_spec, df[~df[ID_FIELD].astype(str).isin(ids)]))
    # validity: other marks must not have moved (e.g. data-driven domains shrinking)
    wm = without.marks.dropna(subset=["id"]).drop_duplicates("id").set_index("id")
    ref = m[~m.id.astype(str).isin(ids)].drop_duplicates("id").set_index("id")
    common = ref.index.intersection(wm.index)
    samp = common if len(common) <= 2000 else pd.Index(rng.choice(common, 2000, replace=False))
    moved = float(np.max(np.hypot(ref.loc[samp].x - wm.loc[samp].x, ref.loc[samp].y - wm.loc[samp].y))) if len(samp) else 0.0
    out["valid"] = bool(moved < 0.5 and without.crop.shape == after.crop.shape)
    if not out["valid"]:
        out["visible_share"] = float("nan")
        out["invalid_reason"] = f"other marks moved by up to {moved:.1f}px without special rows"
        return out
    h, w = after.crop.shape[:2]
    de_img = _de(after.crop, without.crop)
    vis = []
    for _, s in sm.drop_duplicates("id", keep="last").iterrows():  # topmost drawn copy
        R = max(int(np.ceil(s.r)) + 1, 1)
        x0, x1 = max(int(s.x) - R, 0), min(int(s.x) + R + 1, w)
        y0, y1 = max(int(s.y) - R, 0), min(int(s.y) + R + 1, h)
        if x0 >= x1 or y0 >= y1:
            vis.append(False)
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = (xx + 0.5 - s.x) ** 2 + (yy + 0.5 - s.y) ** 2 <= max(s.r, 0.7) ** 2
        vis.append(bool(disk.any() and de_img[y0:y1, x0:x1][disk].mean() >= min_de))
    out["visible_share"] = round(float(np.mean(vis)), 6)
    return out


def score(before_spec: dict, after_spec: dict, df: pd.DataFrame, special_ids: list[str], before: Rendered | None = None,
          seed: int = 0) -> dict:
    """before_spec / after_spec: placeholder-data specs; df: the task's rows."""
    rng = np.random.default_rng(seed)
    before = before or render_for_eval(attach_data(before_spec, df))
    after_full = attach_data(after_spec, df)
    after = render_for_eval(after_full)
    res = {
        "row_changing_transforms": uses_row_changing_transform(after_spec),
        "warnings": after.warnings,
        "plot_size": [after.plot_w, after.plot_h],
        "fidelity": fidelity(before, after, len(df), rng),
        "clutter_after": {"density_order": density_order(after), "indistinguishable": indistinguishable(after)},
        "clutter_before": {"density_order": density_order(before), "indistinguishable": indistinguishable(before)},
        "special_after": special_visibility(after_spec, df, after, special_ids, rng=rng),
    }
    return res
