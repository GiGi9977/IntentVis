import copy

import pytest

from evaluation.metrics.scene import render_for_eval, score
from intentvis.data.synthetic import gaussian_mixture_scatter
from intentvis.render.spec_io import attach_data, inject_description_id, strip_data, uses_row_changing_transform


@pytest.fixture(scope="module")
def setup():
    df = gaussian_mixture_scatter(3000, seed=3)
    df["x"] = df.x.round(1)  # create exact ties, like integer-valued real data
    spec = {
        "width": 300, "height": 200, "background": "white", "data": {"name": "table"},
        "mark": {"type": "circle", "size": 20, "opacity": 0.7},
        "encoding": {
            "x": {"field": "x", "type": "quantitative", "scale": {"domain": [-15, 15], "nice": False}},
            "y": {"field": "y", "type": "quantitative", "scale": {"domain": [-15, 15], "nice": False}},
        },
    }
    special = df.loc[df.is_outlier, "id"].tolist()
    before = render_for_eval(attach_data(spec, df))
    return df, spec, special, before


def test_attach_and_strip_data(setup):
    df, spec, _, _ = setup
    s = copy.deepcopy(spec)
    s["layer"] = [{"mark": "circle", "data": {"values": [{"x": 999}]}}]
    full = attach_data(s, df)
    assert len(full["data"]["values"]) == len(df)
    assert "data" not in full["layer"][0]
    assert strip_data(full)["data"] == {"name": "table"}


def test_description_injection_skips_grouping_only(setup):
    _, spec, _, _ = setup
    f = copy.deepcopy(spec)
    f["transform"] = [{"filter": "datum.x > 0"}]
    assert inject_description_id(f)["encoding"]["description"]["field"] == "id"
    g = copy.deepcopy(spec)
    g["encoding"]["x"]["bin"] = True
    assert "description" not in inject_description_id(g)["encoding"]
    assert "bin" in uses_row_changing_transform(g)


def test_identity_edit_is_faithful(setup):
    df, spec, special, before = setup
    s = score(spec, spec, df, special, before=before)
    f = s["fidelity"]
    assert f["rows_preserved"] == 1.0
    assert f["x_pair_order_violation"] == 0 and f["y_pair_order_violation"] == 0
    assert f["x_tie_split_share"] == 0


def test_filter_and_jitter_are_detected(setup):
    df, spec, special, before = setup
    flt = copy.deepcopy(spec)
    flt["transform"] = [{"filter": "datum.x > 0"}]
    assert score(spec, flt, df, special, before=before)["fidelity"]["rows_preserved"] < 0.9

    jit = copy.deepcopy(spec)
    jit["transform"] = [{"calculate": "datum.x + (random() - 0.5) * 0.3", "as": "xj"}]
    jit["encoding"]["x"]["field"] = "xj"
    f = score(spec, jit, df, special, before=before)["fidelity"]
    assert f["x_tie_split_share"] > 0.5  # exact ties broken
    assert f["x_pair_order_violation"] > 0


def test_emphasis_overlay_raises_special_visibility(setup):
    df, spec, special, before = setup
    base = score(spec, spec, df, special, before=before)["special_after"]["visible_share"]
    e = copy.deepcopy(spec)
    enc, mark = e.pop("encoding"), e.pop("mark")
    e["encoding"] = enc
    e["layer"] = [{"mark": mark},
                  {"mark": {"type": "circle", "size": 60, "opacity": 1, "color": "#e45756"},
                   "transform": [{"filter": "datum.is_outlier"}]}]
    s = score(spec, e, df, special, before=before)
    assert s["fidelity"]["rows_preserved"] == 1.0
    assert s["special_after"]["valid"]
    assert s["special_after"]["visible_share"] == 1.0 > base
