import numpy as np
import pytest

from evaluation.metrics.rendered import (
    density_order_spearman,
    indistinguishable_fraction,
    special_visibility_rendered,
)
from intentvis.data.synthetic import gaussian_mixture_scatter
from intentvis.render.vegalite import LayerStyle, build_scatter_spec, default_style, render_png, scene_from_spec
from intentvis.solver.raster import rasterize


@pytest.fixture(scope="module")
def df():
    return gaussian_mixture_scatter(5_000, seed=1)


def test_synthetic_is_seeded_and_has_outliers(df):
    again = gaussian_mixture_scatter(5_000, seed=1)
    assert df.equals(again)
    assert df["is_outlier"].sum() == 6
    assert df["id"].is_unique


def test_spec_roundtrip_positions(df):
    style = default_style(df)
    scene = scene_from_spec(build_scatter_spec(df, style, bare=True))
    (x0, x1), (y0, y1) = style.x_domain, style.y_domain
    assert np.allclose(scene.px, (df.x - x0) / (x1 - x0) * style.width)
    assert np.allclose(scene.py, (y1 - df.y) / (y1 - y0) * style.height)


def test_raster_agrees_with_vlconvert(df):
    style = default_style(df, layers=[LayerStyle("c", "#000000", 0.3, 30)])
    spec = build_scatter_spec(df, style, bare=True)
    png_dark = 1 - render_png(spec).mean(-1)
    ras_dark = 1 - rasterize(scene_from_spec(spec), 2).image().mean(-1)
    assert png_dark.shape == ras_dark.shape
    cov_p, cov_r = png_dark > 0.05, ras_dark > 0.05
    assert (cov_p & cov_r).sum() / (cov_p | cov_r).sum() > 0.95
    assert np.abs(png_dark - ras_dark).mean() < 0.01


def test_low_opacity_preserves_density_order(df):
    def spec(op):
        return build_scatter_spec(df, default_style(df, layers=[LayerStyle("c", "#000000", op, 30)]), bare=True)

    assert density_order_spearman(spec(0.05)) > density_order_spearman(spec(1.0))
    assert indistinguishable_fraction(spec(1.0)) > indistinguishable_fraction(spec(0.05))


def test_hidden_outlier_becomes_visible_with_emphasis_layer(df):
    special = df.loc[df.is_outlier, "id"].tolist()
    plain = build_scatter_spec(df, default_style(df, layers=[LayerStyle("c", "#4c78a8", 1.0, 30)]), bare=True)
    res = special_visibility_rendered(plain, special)
    assert not res["all_visible"]  # the outlier placed in the dense core is hidden

    layers = [LayerStyle("c", "#4c78a8", 1.0, 30), LayerStyle("e", "#e45756", 1.0, 60)]
    layer_of = np.where(df.is_outlier, "e", "c")
    emph = build_scatter_spec(df, default_style(df, layers=layers), layer_of, bare=True)
    assert special_visibility_rendered(emph, special)["all_visible"]


def test_eval_rejects_spec_with_axes(df):
    with pytest.raises(ValueError):
        density_order_spearman(build_scatter_spec(df, default_style(df)))
