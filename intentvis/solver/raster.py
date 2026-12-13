"""Fast numpy rasterization of a scatter Scene and the pipeline-side clutter metrics.

Used by the parameter solver (many candidates per edit) and the verifier. The evaluation
harness has its own, independent implementation working on vl-convert PNGs
(`evaluation/metrics/rendered.py`); do not import one from the other (agent.md §2.6).

Geometry follows Vega: a circle of symbol size `s` has radius sqrt(s)/2 and is drawn in
continuous pixel coordinates. We rasterize on a grid `supersample` times finer than the
output, a sub-pixel being covered when its centre lies inside the disk.

Compositing is exact for our restricted spec form: within one layer all marks share color and
opacity, so k overlapping marks of a layer act like one mark of opacity 1-(1-a)^k, whatever
their order; layers are then composited over a white background in draw order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from intentvis.render.vegalite import Scene

_CHUNK = 20_000


def hex_to_rgb(color: str) -> np.ndarray:
    c = color.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return np.array([int(c[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64) / 255.0


def _stamp(px, py, r, s, ws, hs):
    """Yield (local_mark_index, flat_subpixel_index) pairs for disks, chunked over marks."""
    rad = r * s
    R = int(np.ceil(rad)) + 1
    off = np.arange(-R, R + 1)
    for start in range(0, len(px), _CHUNK):
        cx = px[start : start + _CHUNK] * s
        cy = py[start : start + _CHUNK] * s
        bx = np.floor(cx).astype(np.int64)
        by = np.floor(cy).astype(np.int64)
        gx = bx[:, None, None] + off[None, None, :]
        gy = by[:, None, None] + off[None, :, None]
        dx = gx + 0.5 - cx[:, None, None]
        dy = gy + 0.5 - cy[:, None, None]
        keep = (dx * dx + dy * dy <= rad * rad) & (gx >= 0) & (gx < ws) & (gy >= 0) & (gy < hs)
        m = np.broadcast_to(np.arange(len(cx))[:, None, None], keep.shape)[keep] + start
        flat = (np.broadcast_to(gy, keep.shape) * ws + np.broadcast_to(gx, keep.shape))[keep]
        yield m, flat


@dataclass
class Raster:
    scene: Scene
    s: int
    layer_counts: np.ndarray  # (L, Hs*Ws) marks of each layer covering each sub-pixel
    top_rank: np.ndarray  # (Hs*Ws,) draw rank of the topmost mark, -1 if empty
    own_area: np.ndarray  # (n,) in-bounds sub-pixels per mark (row order)
    visible_area: np.ndarray  # (n,) sub-pixels where the mark is topmost (row order)
    rank_of_row: np.ndarray  # (n,) draw rank of each row

    @property
    def shape(self) -> tuple[int, int]:
        return self.scene.height * self.s, self.scene.width * self.s

    @property
    def count(self) -> np.ndarray:
        return self.layer_counts.sum(axis=0)

    def accumulated_alpha(self) -> np.ndarray:
        transmit = np.ones(self.layer_counts.shape[1])
        for l, lyr in enumerate(self.scene.layers):
            transmit *= (1.0 - lyr.opacity) ** self.layer_counts[l]
        return 1.0 - transmit

    def composite(self, layer_counts: np.ndarray | None = None) -> np.ndarray:
        """RGB over white, (Hs*Ws, 3) in [0,1]."""
        lc = self.layer_counts if layer_counts is None else layer_counts
        out = np.ones((lc.shape[1], 3))
        for l, lyr in enumerate(self.scene.layers):
            a = 1.0 - (1.0 - lyr.opacity) ** lc[l]
            out = out * (1.0 - a)[:, None] + hex_to_rgb(lyr.color)[None, :] * a[:, None]
        return out

    def image(self) -> np.ndarray:
        """Composite downsampled to output resolution, (H, W, 3) — comparable to a PNG."""
        hs, ws = self.shape
        img = self.composite().reshape(hs, ws, 3)
        s = self.s
        return img.reshape(hs // s, s, ws // s, s, 3).mean(axis=(1, 3))

    def mark_pixels(self, row: int) -> np.ndarray:
        sc = self.scene
        lyr = sc.layers[sc.layer_idx[row]]
        hs, ws = self.shape
        (_, flat), = _stamp(sc.px[row : row + 1], sc.py[row : row + 1], lyr.radius, self.s, ws, hs)
        return flat


def rasterize(scene: Scene, supersample: int = 2) -> Raster:
    s = int(supersample)
    hs, ws = scene.height * s, scene.width * s
    n = len(scene.px)
    order = scene.draw_order()
    rank_of_row = np.empty(n, dtype=np.int64)
    rank_of_row[order] = np.arange(n)

    layer_counts = np.zeros((len(scene.layers), hs * ws), dtype=np.int32)
    top_rank = np.full(hs * ws, -1, dtype=np.int64)
    own_area = np.zeros(n, dtype=np.int64)

    for l, lyr in enumerate(scene.layers):
        rows = np.flatnonzero(scene.layer_idx == l)
        if rows.size == 0:
            continue
        for m, flat in _stamp(scene.px[rows], scene.py[rows], lyr.radius, s, ws, hs):
            gr = rows[m]
            layer_counts[l] += np.bincount(flat, minlength=hs * ws).astype(np.int32)
            np.maximum.at(top_rank, flat, rank_of_row[gr])
            own_area += np.bincount(gr, minlength=n)

    covered = top_rank >= 0
    vis_by_rank = np.bincount(top_rank[covered], minlength=n)
    visible_area = vis_by_rank[rank_of_row]
    return Raster(scene, s, layer_counts, top_rank, own_area, visible_area, rank_of_row)


# ---------------------------------------------------------------- colour
def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(srgb_to_lab(a) - srgb_to_lab(b), axis=-1)


# ---------------------------------------------------------------- metrics
def overdraw_ratio(r: Raster) -> float:
    """Sum of mark areas / union area. 1 = no overlap. Opacity-invariant (geometric)."""
    c = r.count
    union = np.count_nonzero(c)
    return float(c.sum() / union) if union else 1.0


def occluded_fraction(r: Raster, rho: float = 0.5) -> float:
    """Share of on-plot marks with less than `rho` of their area on top (opaque reading)."""
    on = r.own_area > 0
    if not on.any():
        return 0.0
    return float(np.mean(r.visible_area[on] / r.own_area[on] < rho))


def saturation_fraction(r: Raster, sat: float = 0.95) -> float:
    """Share of covered sub-pixels whose accumulated alpha >= sat (density no longer readable).

    Unlike overdraw, this responds to opacity: lowering opacity lets stacked marks keep
    encoding density instead of collapsing into one solid colour.
    """
    c = r.count
    covered = c > 0
    if not covered.any():
        return 0.0
    return float(np.mean(r.accumulated_alpha()[covered] >= sat))


def mark_delta_e(r: Raster, row: int) -> float:
    """Mean CIELAB dE over a mark's own pixels between the chart and the chart without it.

    0 means removing the mark changes nothing (fully hidden or indistinguishable from what is
    under/over it); an isolated mark on white gives a large value.
    """
    flat = r.mark_pixels(row)
    if flat.size == 0:
        return 0.0
    l = r.scene.layer_idx[row]
    lc = r.layer_counts[:, flat].copy()
    with_mark = r.composite(lc)
    lc[l] -= 1
    without = r.composite(lc)
    return float(delta_e(with_mark, without).mean())


def special_visibility(r: Raster, rows: np.ndarray, rho: float = 0.5, min_delta_e: float = 10.0) -> dict:
    """Per-entity visibility of special rows: geometric (top-area share) and perceptual (dE)."""
    rows = np.asarray(rows, dtype=int)
    geo = np.where(r.own_area[rows] > 0, r.visible_area[rows] / np.maximum(r.own_area[rows], 1), 0.0)
    de = np.array([mark_delta_e(r, i) for i in rows])
    visible = (geo >= rho) & (de >= min_delta_e)
    return {
        "ids": r.scene.ids[rows].tolist(),
        "geometric_visible_share": geo.tolist(),
        "delta_e": de.tolist(),
        "visible": visible.tolist(),
        "all_visible": bool(visible.all()) if rows.size else True,
    }


def clutter_report(r: Raster, special_rows: np.ndarray | None = None, cfg: dict | None = None) -> dict:
    cfg = cfg or {}
    rho = cfg.get("visible_rho", 0.5)
    out = {
        "overdraw_ratio": overdraw_ratio(r),
        "occluded_fraction": occluded_fraction(r, rho),
        "saturation_fraction": saturation_fraction(r, cfg.get("saturation_alpha", 0.95)),
    }
    if special_rows is not None:
        out["special"] = special_visibility(r, special_rows, rho, cfg.get("special_min_delta_e", 10.0))
    return out
