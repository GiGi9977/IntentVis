import numpy as np
import pandas as pd
import pytest

from intentvis.render.vegalite import LayerStyle, ScatterStyle, build_scatter_spec, scene_from_spec
from intentvis.solver import raster as R


def make(points, layers, layer_of=None, w=100, h=100):
    df = pd.DataFrame({"id": [f"p{i}" for i in range(len(points))], "x": [p[0] for p in points], "y": [p[1] for p in points]})
    style = ScatterStyle("x", "y", (0.0, 1.0), (0.0, 1.0), w, h, layers)
    spec = build_scatter_spec(df, style, layer_of, bare=True)
    return R.rasterize(scene_from_spec(spec), supersample=4)


def test_single_disk_area_matches_vega_radius():
    size = 400.0  # radius 10 px
    r = make([(0.5, 0.5)], [LayerStyle("c", "#000000", 1.0, size)])
    area_px = r.own_area[0] / r.s**2
    assert area_px == pytest.approx(np.pi * 100, rel=0.02)


def test_overdraw_disjoint_vs_identical():
    lay = [LayerStyle("c", "#000000", 1.0, 100)]
    assert R.overdraw_ratio(make([(0.2, 0.2), (0.8, 0.8)], lay)) == pytest.approx(1.0)
    same = make([(0.5, 0.5), (0.5, 0.5)], lay)
    assert R.overdraw_ratio(same) == pytest.approx(2.0)
    # later-drawn mark fully covers the first
    assert same.visible_area.tolist() == [0, same.own_area[1]]
    assert R.occluded_fraction(same) == pytest.approx(0.5)


def test_overdraw_is_opacity_invariant_but_saturation_is_not():
    pts = [(0.5, 0.5)] * 20
    hi = make(pts, [LayerStyle("c", "#000000", 1.0, 100)])
    lo = make(pts, [LayerStyle("c", "#000000", 0.05, 100)])
    assert R.overdraw_ratio(hi) == pytest.approx(R.overdraw_ratio(lo))
    assert R.saturation_fraction(hi) == pytest.approx(1.0)
    assert R.saturation_fraction(lo) == pytest.approx(0.0)  # 1-0.95^20 = 0.64 < 0.95


def test_top_layer_drawn_last_regardless_of_row_order():
    lay = [LayerStyle("context", "#000000", 1.0, 100), LayerStyle("emph", "#ff0000", 1.0, 100)]
    # row 0 is the emphasized one but appears first in data order
    r = make([(0.5, 0.5), (0.5, 0.5)], lay, layer_of=["emph", "context"])
    assert r.visible_area[0] == r.own_area[0]
    assert r.visible_area[1] == 0


def test_special_hidden_under_same_colour_but_visible_when_emphasized():
    pts = [(0.5, 0.5)] * 5
    same = make(pts, [LayerStyle("c", "#000000", 1.0, 100)])
    vis = R.special_visibility(same, np.array([0]))
    assert vis["visible"] == [False]
    emph = make(pts, [LayerStyle("c", "#000000", 1.0, 100), LayerStyle("e", "#ff0000", 1.0, 100)],
                layer_of=["e", "c", "c", "c", "c"])
    vis = R.special_visibility(emph, np.array([0]))
    assert vis["visible"] == [True]


def test_isolated_mark_is_visible():
    r = make([(0.2, 0.2), (0.8, 0.8)], [LayerStyle("c", "#4c78a8", 0.7, 60)])
    assert R.special_visibility(r, np.array([1]))["all_visible"]


def test_composite_matches_closed_form():
    r = make([(0.5, 0.5)] * 3, [LayerStyle("c", "#000000", 0.5, 100)])
    centre = r.count.argmax()
    assert r.composite()[centre] == pytest.approx(np.full(3, 0.5**3))
