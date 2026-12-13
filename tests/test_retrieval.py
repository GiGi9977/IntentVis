from intentvis.operators.registry import REGISTRY
from intentvis.retrieval.index import EVIDENCE, Query, load_cards, retrieve


def ids(hits):
    return [h.card["id"] for h in hits]


DENSE_VALUE_SCATTER = {"position_encodes": "value", "exact_overlap": 0.96, "n_rows": 231083, "skewed": True,
                       "censored": True, "has_nonpositive": True, "temporal_x": False, "color_categories": 0}


def test_all_cards_valid_sourced_and_operators_registered():
    cards = load_cards()
    assert len(cards) >= 25
    for c in cards:
        assert c["sources"] and all(s["evidence"] in EVIDENCE for s in c["sources"])
        for op in c.get("operators", []) + c.get("forbids", []):
            assert op in REGISTRY


def test_density_trend_request_on_dense_value_scatter():
    q = Query("scatter", task="trend", problems=["occlusion", "hidden_pattern"], data=DENSE_VALUE_SCATTER,
              explicit_method="density_color", text="use a color gradient to show density and see the delay trend")
    r = retrieve(q)
    top = ids(r.recommendations)
    assert top[0] == "colour-by-local-density"               # the user's named method ranks first
    assert "smoother-over-noisy-scatter" in top               # and the stated goal (trend) is covered
    assert "bounded_jitter" in r.forbidden                    # value axes: no jitter
    assert "log_scale" in r.forbidden                         # delay has negative values
    tiers = [REGISTRY[o].tier for o in r.operators]
    assert tiers == sorted(tiers, key=["always", "budgeted", "authorized"].index)


def test_outlier_task_forbids_aggregation():
    q = Query("scatter", task="anomaly", problems=["occlusion"], data=DENSE_VALUE_SCATTER)
    r = retrieve(q)
    assert {"hexbin_aggregate", "sample_or_filter"} <= r.forbidden
    assert "hexbin_aggregate" not in r.operators


def test_data_quality_forbids_moving_or_dropping():
    q = Query("scatter", task="distribution", problems=["data_quality"],
              data={"position_encodes": "value", "censored": True, "n_rows": 20640})
    r = retrieve(q)
    assert "show-data-quality-explicitly" in ids(r.recommendations)
    assert "annotate_boundary" in r.operators
    assert {"bounded_jitter", "sample_or_filter"} <= r.forbidden


def test_network_clusters_get_modularity_layout():
    q = Query("nodelink", task="group", problems=["hidden_structure"], data={"position_encodes": "layout"},
              text="the clusters blur together, make the groups easier to tell apart")
    r = retrieve(q)
    assert ids(r.recommendations)[0] == "cluster-revealing-layout"
    assert "relayout_by_group" in r.operators


def test_shortlist_comes_from_relevant_cards_only():
    q = Query("nodelink", task="locate", problems=["occlusion"], data={"position_encodes": "layout"},
              explicit_method="relayout", text="airports overlap, spread them out")
    r = retrieve(q)
    assert ids(r.recommendations)[0] == "node-overlap-removal"
    assert "relayout_spread" in r.operators
    assert "emphasize_targets" not in r.operators


def test_bars_never_get_log():
    q = Query("bar", task="compare", problems=["scale"], data={"position_encodes": "value"})
    assert "log_scale" in retrieve(q).forbidden


def test_ablation_modes():
    q = Query("scatter", task="trend", problems=["occlusion"], data={"position_encodes": "value"})
    assert retrieve(q, mode="none").recommendations == []
    r = retrieve(q, mode="all")
    assert len(r.recommendations) + len(r.constraints) == len(load_cards())
