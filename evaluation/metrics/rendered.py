"""Evaluation metrics computed on the *rendered PNG* (vl-convert), independent of the pipeline.

Deliberately shares no code with `intentvis.solver.raster` (agent.md §2.6): positions are
re-derived from the spec here, colours from actual rendered pixels. Only the `render`
helpers (spec construction / PNG I/O) are imported.

Metrics are of a different kind from the solver objective (overdraw/saturation), so that
optimising the objective cannot trivially win the evaluation:
* density_order_spearman — does rendered darkness still rank regions by true data density?
* special_visibility_rendered — does each special entity visibly change the PNG?
* indistinguishable_fraction — share of inked pixels whose colour is within a JND of the
  pure mark colour (density collapsed into a solid blob).
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.stats import spearmanr

from intentvis.render.vegalite import LAYER_FIELD, render_png

JND = 2.3  # CIE76 just-noticeable difference


def _lab(rgb: np.ndarray) -> np.ndarray:
    # Independent sRGB(D65) -> CIELAB conversion.
    c = np.clip(np.asarray(rgb, float), 0, 1)
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    x = (0.4124564 * c[..., 0] + 0.3575761 * c[..., 1] + 0.1804375 * c[..., 2]) / 0.95047
    y = 0.2126729 * c[..., 0] + 0.7151522 * c[..., 1] + 0.0721750 * c[..., 2]
    z = (0.0193339 * c[..., 0] + 0.1191920 * c[..., 1] + 0.9503041 * c[..., 2]) / 1.08883
    eps, kappa = 216 / 24389, 24389 / 27

    def f(t):
        return np.where(t > eps, np.cbrt(t), (kappa * t + 16) / 116)

    fx, fy, fz = f(x), f(y), f(z)
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], axis=-1)


def _de(a, b):
    return np.sqrt(((_lab(a) - _lab(b)) ** 2).sum(-1))


def _positions(spec: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    enc = spec["encoding"]
    vals = spec["data"]["values"]
    (x0, x1), (y0, y1) = enc["x"]["scale"]["domain"], enc["y"]["scale"]["domain"]
    xs = np.array([v[enc["x"]["field"]] for v in vals], float)
    ys = np.array([v[enc["y"]["field"]] for v in vals], float)
    return (xs - x0) / (x1 - x0) * spec["width"], (y1 - ys) / (y1 - y0) * spec["height"], vals


def _require_bare(spec: dict) -> None:
    if spec.get("padding") != 0 or spec["encoding"]["x"].get("axis", {}) is not None:
        raise ValueError("evaluation renders the bare plot area; build the spec with bare=True")


def density_order_spearman(
    spec: dict,
    png: np.ndarray | None = None,
    grid_cols: int = 120,
    dense_quantile: float = 0.75,
) -> float:
    """Spearman rho between true point count and mean rendered darkness over the *dense*
    grid cells (count >= `dense_quantile` of non-empty cells). 1 = darkness still ranks
    density inside crowded regions; 0 = density information lost (e.g. solid blob).

    Restricting to dense cells matters: over all cells, sparse cells dominate and coverage
    alone tracks count, so the metric barely reacts to saturation (measured: rho 0.84 vs
    0.85 for opacity 1 vs 0.05 at n=1e5; dense-cell rho: 0 vs 0.98).
    """
    _require_bare(spec)
    png = render_png(spec) if png is None else png
    px, py, _ = _positions(spec)
    h, w = png.shape[:2]
    gx, gy = grid_cols, max(1, round(grid_cols * h / w))
    cx = np.clip((px / w * gx).astype(int), 0, gx - 1)
    cy = np.clip((py / h * gy).astype(int), 0, gy - 1)
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    counts = np.bincount(cy[inside] * gx + cx[inside], minlength=gx * gy)

    dark = 1.0 - png.mean(axis=-1)
    cell_h, cell_w = h // gy, w // gx
    dark = dark[: cell_h * gy, : cell_w * gx].reshape(gy, cell_h, gx, cell_w).mean(axis=(1, 3)).ravel()
    nonempty = counts > 0
    if nonempty.sum() < 3:
        return float("nan")
    m = counts >= np.quantile(counts[nonempty], dense_quantile)
    if np.ptp(dark[m]) < 1e-6:  # uniformly saturated: no density information left
        return 0.0
    rho, _ = spearmanr(counts[m], dark[m])
    return float(rho)


def indistinguishable_fraction(spec: dict, png: np.ndarray | None = None, ink_threshold: float = 0.05) -> float:
    """Share of inked pixels within one JND of a layer's pure mark colour."""
    _require_bare(spec)
    png = render_png(spec) if png is None else png
    inked = (1.0 - png.mean(axis=-1)) > ink_threshold
    if not inked.any():
        return 0.0
    colors = []
    for lyr in spec["layer"]:
        hx = lyr["mark"]["color"].lstrip("#")
        colors.append(np.array([int(hx[i : i + 2], 16) for i in (0, 2, 4)]) / 255.0)
    pix = png[inked]
    near = np.zeros(len(pix), bool)
    for c in colors:
        near |= _de(pix, np.broadcast_to(c, pix.shape)) < JND
    return float(near.mean())


def special_visibility_rendered(spec: dict, special_ids: list[str], id_field: str = "id", min_delta_e: float = 10.0) -> dict:
    """Render with and without the special rows; an entity is visible if the PNG changes by
    >= min_delta_e (mean CIE76 over its disk)."""
    _require_bare(spec)
    ids = set(map(str, special_ids))
    full = render_png(spec)
    without = copy.deepcopy(spec)
    without["data"]["values"] = [v for v in spec["data"]["values"] if str(v[id_field]) not in ids]
    bg = render_png(without)

    px, py, vals = _positions(spec)
    size_by_layer = {l["name"]: float(l["mark"].get("size", 30.0)) for l in spec["layer"]}
    h, w = full.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    out = {"ids": [], "delta_e": [], "visible": []}
    for i, v in enumerate(vals):
        if str(v[id_field]) not in ids:
            continue
        r = np.sqrt(size_by_layer[v[LAYER_FIELD]]) / 2.0
        disk = (xx + 0.5 - px[i]) ** 2 + (yy + 0.5 - py[i]) ** 2 <= r * r
        de = float(_de(full[disk], bg[disk]).mean()) if disk.any() else 0.0
        out["ids"].append(str(v[id_field]))
        out["delta_e"].append(de)
        out["visible"].append(de >= min_delta_e)
    out["all_visible"] = all(out["visible"])
    return out
