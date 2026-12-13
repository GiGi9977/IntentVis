"""Structural constraints per chart kind and the node-readability requirement for group goals
(intentvis/verify/goal_checks.py). Small synthetic charts; the checks are measured on the rendered chart."""
import copy

import pandas as pd

from baselines.common import Task
from intentvis.pipeline import build_context
from intentvis.verify.goal_checks import check_goals

SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"
NOAXIS = {"axis": None, "scale": {"domain": [-2, 102], "nice": False, "zero": False}}
LK = lambda key, a: {"lookup": key, "from": {"data": {"name": "table"}, "key": "id", "fields": ["x", "y"]}, "as": a}


def net_spec(color=None):
    node_enc = {"x": {"field": "x", "type": "quantitative", **NOAXIS}, "y": {"field": "y", "type": "quantitative", **NOAXIS}}
    if color:
        node_enc["color"] = {"field": color, "type": "nominal"}
    return {"$schema": SCHEMA, "width": 400, "height": 400, "data": {"name": "table"}, "layer": [
        {"transform": [{"filter": "datum.kind === 'edge'"}, LK("src", ["sx", "sy"]), LK("dst", ["tx", "ty"])],
         "mark": {"type": "rule", "opacity": 0.3},
         "encoding": {"x": {"field": "sx", "type": "quantitative", **NOAXIS}, "y": {"field": "sy", "type": "quantitative", **NOAXIS},
                      "x2": {"field": "tx"}, "y2": {"field": "ty"}}},
        {"transform": [{"filter": "datum.kind === 'node'"}], "mark": {"type": "circle", "size": 150}, "encoding": node_enc}]}


def net_task(xy, group):
    rows = [{"id": f"n{i}", "kind": "node", "x": x, "y": y, "grp": g, "src": None, "dst": None} for i, ((x, y), g) in enumerate(zip(xy, group))]
    rows += [{"id": f"e{i}_{i + 1}", "kind": "edge", "x": None, "y": None, "grp": None, "src": f"n{i}", "dst": f"n{i + 1}"}
             for i in range(len(xy) - 1)]
    meta = {"fields": {c: {"role": "layout"} for c in ("x", "y")}}
    return Task("t", {"id": "t", "request": ""}, net_spec(), pd.DataFrame(rows), meta)


def status(task, after, goals=(), groups=None):
    ctx = build_context(task)
    res = check_goals(list(goals), task.spec, after, task.df, ctx, pd.Series(False, index=task.df.index), groups)
    return {r["goal"].split("(")[0]: r["status"] for r in res}


XY = [(15, 20), (30, 70), (45, 30), (60, 80), (75, 25), (90, 65)]
GRP = ["a", "a", "a", "b", "b", "b"]


def test_network_intact_passes():
    t = net_task(XY, GRP)
    s = status(t, t.spec)
    assert s["rows_preserved"] == s["edges_preserved"] == s["edges_attached"] == "PASS"


def test_deleting_the_edges_fails():
    t = net_task(XY, GRP)
    after = copy.deepcopy(t.spec)
    after["layer"] = after["layer"][1:]
    s = status(t, after)
    assert s["edges_preserved"] == "FAIL"


def test_moving_nodes_but_not_edges_fails():
    t = net_task(XY, GRP)
    after = copy.deepcopy(t.spec)
    nodes = after["layer"][1]
    nodes["transform"].append({"calculate": "datum.x + 20", "as": "x2"})
    nodes["encoding"]["x"]["field"] = "x2"
    assert status(t, after)["edges_attached"] == "FAIL"


def test_group_goal_requires_readable_nodes():
    goals = [{"primitive": "distinguishable", "subject": "the groups"}]
    groups = pd.Series(GRP, index=[f"n{i}" for i in range(6)])
    stacked = [(20, 50)] * 3 + [(80, 50)] * 3                      # two piles, far apart
    t = net_task(stacked, GRP)
    after = net_spec(color="grp")                                  # coloured by group, so colour and space both separate them
    assert status(t, after, goals, groups)["distinguishable"] == "FAIL"   # ...but every node sits on top of another
    spread = [(10, 20), (10, 50), (10, 80), (90, 20), (90, 50), (90, 80)]
    t = net_task(spread, GRP)
    assert status(t, net_spec(color="grp"), goals, groups)["distinguishable"] == "PASS"


def bar_task():
    rows = [{"id": f"r{i}", "m": f"m{i}", "v": 5 + 3 * i} for i in range(6)]
    spec = {"$schema": SCHEMA, "width": 300, "height": 200, "data": {"name": "table"}, "mark": "bar",
            "encoding": {"x": {"field": "m", "type": "nominal"}, "y": {"field": "v", "type": "quantitative"}}}
    return Task("b", {"id": "b", "request": ""}, spec, pd.DataFrame(rows), {"fields": {}})


def test_bar_constraints():
    t = bar_task()
    assert status(t, t.spec)["bars_preserved"] == status(t, t.spec)["bar_axis_zero"] == "PASS"
    cut = copy.deepcopy(t.spec)
    cut["encoding"]["y"]["scale"] = {"zero": False, "domain": [5, 25]}
    assert status(t, cut)["bar_axis_zero"] == "FAIL"
    fewer = copy.deepcopy(t.spec)
    fewer["transform"] = [{"filter": "datum.v < 15"}]
    assert status(t, fewer)["bars_preserved"] == "FAIL"


def test_line_constraint():
    rows = [{"id": f"r{i}{s}", "t": i, "v": i * k, "s": s} for i in range(12) for s, k in (("a", 1), ("b", 2))]
    spec = {"$schema": SCHEMA, "width": 300, "height": 200, "data": {"name": "table"}, "mark": "line",
            "encoding": {"x": {"field": "t", "type": "quantitative"}, "y": {"field": "v", "type": "quantitative"},
                         "color": {"field": "s", "type": "nominal"}}}
    t = Task("l", {"id": "l", "request": ""}, spec, pd.DataFrame(rows), {"fields": {}})
    assert status(t, t.spec)["lines_preserved"] == "PASS"
    one = copy.deepcopy(spec)
    one["transform"] = [{"filter": "datum.s === 'a'"}]
    assert status(t, one)["lines_preserved"] == "FAIL"


def test_nodelink_goal_without_subject_uses_node_overlap_not_lightness():
    goals = [{"primitive": "distinguishable", "subject": "the clusters"}]
    stacked = net_task([(20, 50)] * 3 + [(80, 50)] * 3, GRP)
    assert status(stacked, stacked.spec, goals)["distinguishable"] == "FAIL"       # nodes pile up
    spread = net_task([(10, 20), (10, 50), (10, 80), (90, 20), (90, 50), (90, 80)], GRP)
    assert status(spread, spread.spec, goals)["distinguishable"] == "UNVERIFIED"   # readable, separation not measurable


def test_goal_without_a_measure_for_the_chart_kind_is_unverified():
    t = bar_task()
    goals = [{"primitive": "distinguishable", "subject": "levels of something"}]
    assert status(t, t.spec, goals)["distinguishable"] == "UNVERIFIED"             # no lightness measure on bars


def test_shrinking_the_nodes_does_not_count_as_removing_overlap():
    t = net_task(XY, GRP)
    assert status(t, t.spec)["node_size_kept"] == "PASS"
    small = copy.deepcopy(t.spec)
    small["layer"][1]["mark"]["size"] = 10                           # original is 150
    assert status(t, small)["node_size_kept"] == "FAIL"
    half = copy.deepcopy(t.spec)
    half["layer"][1]["mark"]["size"] = 90
    assert status(t, half)["node_size_kept"] == "PASS"


def test_bars_stacked_on_one_position_are_not_preserved():
    t = bar_task()
    stacked = copy.deepcopy(t.spec)
    stacked["encoding"]["x"] = {"datum": "all", "type": "nominal"}   # every bar piled into one column
    assert status(t, stacked)["bars_preserved"] == "FAIL"


def test_highlight_goal_on_bars_needs_a_few_bars_to_stand_out():
    t = bar_task()
    goals = [{"primitive": "distinguishable", "subject": "the highest and lowest bars versus the other bars"}]
    assert status(t, t.spec, goals)["distinguishable"] == "FAIL"          # every bar the same colour
    hl = copy.deepcopy(t.spec)
    hl["encoding"]["color"] = {"condition": {"test": "datum.v > 16", "value": "#E69F00"}, "value": "#bbbbbb"}
    assert status(t, hl, goals)["distinguishable"] == "PASS"


def test_checks_follow_what_the_chart_draws_not_its_kind():
    rows = [{"id": f"r{i}", "a": "abcd"[i % 4], "b": "xyz"[i % 3], "v": i} for i in range(60)]
    heat = {"$schema": SCHEMA, "width": 200, "height": 150, "data": {"name": "table"}, "mark": "rect",
            "encoding": {"x": {"field": "a", "type": "ordinal"}, "y": {"field": "b", "type": "ordinal"},
                         "color": {"field": "v", "aggregate": "mean", "type": "quantitative"}}}
    t = Task("h", {"id": "h", "request": ""}, heat, pd.DataFrame(rows), {"fields": {}})
    names = set(status(t, t.spec))
    assert names == {"values_preserved", "panels_kept"}        # no bars, lines, edges or row marks drawn: those checks do not apply


def test_colour_filled_chart_needs_several_lightness_levels():
    rows = [{"id": f"r{i}", "a": f"a{i % 6}", "b": f"b{i % 5}", "v": i} for i in range(60)]
    enc = {"x": {"field": "a", "type": "ordinal"}, "y": {"field": "b", "type": "ordinal"},
           "color": {"field": "v", "aggregate": "mean", "type": "quantitative"}}
    heat = {"$schema": SCHEMA, "width": 240, "height": 180, "data": {"name": "table"}, "mark": "rect", "encoding": enc}
    t = Task("h", {"id": "h", "request": ""}, heat, pd.DataFrame(rows), {"fields": {}})
    goals = [{"primitive": "distinguishable", "subject": "differences between the cells"}]
    flat = copy.deepcopy(heat)
    flat["encoding"]["color"]["scale"] = {"range": ["#dddddd", "#d4d4d4"]}      # all cells nearly the same lightness
    assert status(t, flat, goals)["distinguishable"] == "FAIL"
    assert status(t, heat, goals)["distinguishable"] == "PASS"
    plain = copy.deepcopy(heat)
    plain["encoding"]["color"] = {"field": "a", "type": "nominal"}              # no colour-encoded quantity: not measurable
    assert status(t, plain, goals)["distinguishable"] == "UNVERIFIED"


def test_side_by_side_panels_keep_position_fields_if_one_panel_does():
    rows = [{"id": f"r{i}", "a": f"a{i % 6}", "b": f"b{i % 5}", "v": i} for i in range(60)]
    enc = {"x": {"field": "a", "type": "ordinal"}, "y": {"field": "b", "type": "ordinal"},
           "color": {"field": "v", "aggregate": "mean", "type": "quantitative"}}
    heat = {"$schema": SCHEMA, "width": 240, "height": 180, "data": {"name": "table"}, "mark": "rect", "encoding": enc}
    t = Task("h", {"id": "h", "request": ""}, heat, pd.DataFrame(rows), {"fields": {}})
    bars = {"mark": "bar", "encoding": {"x": {"field": "v", "aggregate": "mean", "type": "quantitative"}, "y": {"field": "b", "type": "nominal"}}}
    side = {"$schema": SCHEMA, "data": {"name": "table"}, "hconcat": [{"mark": "rect", "encoding": enc}, bars]}
    assert status(t, side)["values_preserved"] == "PASS"
    gone = {"$schema": SCHEMA, "data": {"name": "table"}, "hconcat": [bars]}
    assert status(t, gone)["values_preserved"] == "FAIL"


def test_adding_a_new_chart_next_to_the_original_fails():
    rows = [{"id": f"r{i}", "a": f"a{i % 6}", "b": f"b{i % 5}", "v": i} for i in range(60)]
    enc = {"x": {"field": "a", "type": "ordinal"}, "y": {"field": "b", "type": "ordinal"},
           "color": {"field": "v", "aggregate": "mean", "type": "quantitative"}}
    heat = {"$schema": SCHEMA, "width": 240, "height": 180, "data": {"name": "table"}, "mark": "rect", "encoding": enc}
    t = Task("h", {"id": "h", "request": ""}, heat, pd.DataFrame(rows), {"fields": {}})
    bars = {"mark": "bar", "encoding": {"x": {"field": "v", "aggregate": "mean", "type": "quantitative"}, "y": {"field": "b", "type": "nominal"}}}
    side = {"$schema": SCHEMA, "data": {"name": "table"}, "hconcat": [{"mark": "rect", "encoding": enc}, bars]}
    assert status(t, side)["panels_kept"] == "FAIL"
    assert status(t, t.spec)["panels_kept"] == "PASS"
    labelled = {"$schema": SCHEMA, "data": {"name": "table"}, "layer": [{"mark": "rect", "encoding": enc},
                {"mark": "text", "encoding": {**enc, "text": {"field": "v", "aggregate": "mean", "type": "quantitative"}}}]}
    assert status(t, labelled)["panels_kept"] == "PASS"       # layers are not new charts


def test_isolated_target_picks_points_far_from_all_others_not_just_large_values():
    from intentvis.pipeline import Target, ground
    rng = __import__("numpy").random.default_rng(0)
    rows = [{"id": f"r{i}", "x": float(rng.normal(0, 1)), "y": float(rng.normal(0, 1))} for i in range(300)]
    rows += [{"id": "far", "x": 9.0, "y": 9.0}, {"id": "tall", "x": 0.0, "y": 3.0}]   # one far from everything, one merely large y
    df = pd.DataFrame(rows)
    m = ground(Target(kind="rows", field="y", op="isolated", by="x", k=1), df)
    assert df.loc[m, "id"].tolist() == ["far"]
