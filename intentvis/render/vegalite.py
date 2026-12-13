"""Vega-Lite scatterplot specs: build, parse back into a pixel-space scene, render headlessly.

We support a restricted, explicit form of layered scatterplot so that the numpy raster in
`intentvis.solver.raster` can read *exactly* what Vega renders:

* one layer per mark style (e.g. "context", "emphasis"); a row belongs to the layer named in
  the `_layer` field, and layers are drawn in list order (later = on top);
* `circle` marks with constant color / opacity / size per layer;
* quantitative x/y with an explicit linear domain (`nice: false, zero: false`).

Vega geometry facts (verified against vl-convert, see tests/test_render.py):
* symbol `size` is the area of the bounding *square*, so a circle's radius is sqrt(size)/2;
* x maps linearly to [0, width], y to [height, 0], in continuous pixel coordinates.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import vl_convert as vlc
from PIL import Image

LAYER_FIELD = "_layer"
SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"


@dataclass(frozen=True)
class LayerStyle:
    name: str
    color: str = "#4c78a8"
    opacity: float = 1.0
    size: float = 30.0  # Vega symbol size (bounding-square area, px^2)

    @property
    def radius(self) -> float:
        return float(np.sqrt(self.size) / 2.0)


@dataclass
class ScatterStyle:
    x_field: str
    y_field: str
    x_domain: tuple[float, float]
    y_domain: tuple[float, float]
    width: int = 600
    height: int = 400
    layers: list[LayerStyle] = field(default_factory=lambda: [LayerStyle("context")])
    x_title: str | None = None
    y_title: str | None = None


def padded_domain(values: np.ndarray, pad: float = 0.03) -> tuple[float, float]:
    lo, hi = float(np.min(values)), float(np.max(values))
    span = hi - lo or 1.0
    return lo - pad * span, hi + pad * span


def default_style(df: pd.DataFrame, x: str = "x", y: str = "y", **kw) -> ScatterStyle:
    return ScatterStyle(x, y, padded_domain(df[x].to_numpy()), padded_domain(df[y].to_numpy()), **kw)


def build_scatter_spec(
    df: pd.DataFrame,
    style: ScatterStyle,
    layer_of: pd.Series | np.ndarray | None = None,
    *,
    id_field: str = "id",
    bare: bool = False,
) -> dict:
    """Build a layered Vega-Lite spec.

    `layer_of[i]` names the layer of row i; default puts every row in the first layer.
    `bare=True` drops axes and padding so the PNG is exactly the plot area (used by
    measurement and calibration).
    """
    names = [l.name for l in style.layers]
    if layer_of is None:
        layer_of = np.full(len(df), names[0], dtype=object)
    layer_of = np.asarray(layer_of, dtype=object)
    unknown = set(np.unique(layer_of)) - set(names)
    if unknown:
        raise ValueError(f"rows assigned to undeclared layers: {sorted(unknown)}")

    data = pd.DataFrame(
        {
            id_field: df[id_field].astype(str).to_numpy(),
            style.x_field: df[style.x_field].to_numpy(dtype=float),
            style.y_field: df[style.y_field].to_numpy(dtype=float),
            LAYER_FIELD: layer_of,
        }
    )

    def axis(title):
        return None if bare else {"title": title}

    encoding = {
        "x": {
            "field": style.x_field,
            "type": "quantitative",
            "scale": {"domain": list(style.x_domain), "nice": False, "zero": False},
            "axis": axis(style.x_title or style.x_field),
        },
        "y": {
            "field": style.y_field,
            "type": "quantitative",
            "scale": {"domain": list(style.y_domain), "nice": False, "zero": False},
            "axis": axis(style.y_title or style.y_field),
        },
    }
    layers = [
        {
            "name": l.name,
            "transform": [{"filter": f"datum.{LAYER_FIELD} === '{l.name}'"}],
            "mark": {
                "type": "circle",
                "color": l.color,
                "opacity": l.opacity,
                "size": l.size,
                "clip": True,
            },
        }
        for l in style.layers
    ]
    spec: dict = {
        "$schema": SCHEMA,
        "width": style.width,
        "height": style.height,
        "background": "white",
        "data": {"values": data.to_dict(orient="records")},
        "encoding": encoding,
        "layer": layers,
        "config": {"view": {"stroke": None if bare else "#ddd"}},
    }
    if bare:
        spec["padding"] = 0
        spec["autosize"] = {"type": "none"}
    return spec


# ---------------------------------------------------------------- spec -> scene
@dataclass
class Scene:
    """Pixel-space view of a scatter spec: what the raster draws."""

    width: int
    height: int
    px: np.ndarray  # (n,) continuous pixel x
    py: np.ndarray  # (n,) continuous pixel y (0 = top)
    layer_idx: np.ndarray  # (n,) index into `layers`
    layers: list[LayerStyle]
    ids: np.ndarray  # (n,) row ids, str

    def draw_order(self) -> np.ndarray:
        """Row indices in the order Vega draws them (layer-major, then data order)."""
        return np.argsort(self.layer_idx, kind="stable")


def scene_from_spec(spec: dict, *, id_field: str = "id") -> Scene:
    """Parse a spec produced by `build_scatter_spec` (or of the same restricted form)."""
    enc = spec["encoding"]
    xf, yf = enc["x"]["field"], enc["y"]["field"]
    x0, x1 = enc["x"]["scale"]["domain"]
    y0, y1 = enc["y"]["scale"]["domain"]
    w, h = int(spec["width"]), int(spec["height"])

    layers: list[LayerStyle] = []
    name_to_idx: dict[str, int] = {}
    for i, lyr in enumerate(spec["layer"]):
        m = lyr["mark"]
        if m.get("type") != "circle":
            raise ValueError("raster supports circle marks only")
        layers.append(
            LayerStyle(lyr["name"], m.get("color", "#4c78a8"), float(m.get("opacity", 1.0)), float(m.get("size", 30.0)))
        )
        name_to_idx[lyr["name"]] = i

    df = pd.DataFrame.from_records(spec["data"]["values"])
    px = (df[xf].to_numpy(float) - x0) / (x1 - x0) * w
    py = (1.0 - (df[yf].to_numpy(float) - y0) / (y1 - y0)) * h
    layer_idx = df[LAYER_FIELD].map(name_to_idx).to_numpy()
    return Scene(w, h, px, py, layer_idx.astype(int), layers, df[id_field].astype(str).to_numpy())


# ---------------------------------------------------------------- rendering
def render_png(spec: dict, scale: float = 1.0) -> np.ndarray:
    """Render with vl-convert; returns float RGB array in [0, 1], shape (H, W, 3)."""
    png = vlc.vegalite_to_png(spec, scale=scale)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float64) / 255.0


def save_png(spec: dict, path: str, scale: float = 1.0) -> None:
    with open(path, "wb") as f:
        f.write(vlc.vegalite_to_png(spec, scale=scale))
