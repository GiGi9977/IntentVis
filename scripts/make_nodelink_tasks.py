"""Node-link probe tasks: position encodes LAYOUT, not data values, so moving nodes is legitimate.

Builds datasets.nosync/processed/airport_network/ (top-120 airports by route degree, undirected
routes among them, force-directed layout) and two tasks:
  probe13_network_hairball   "spread the nodes out"       -> moving nodes is the right answer
  probe14_network_regions    "group them by region"       -> spatial grouping or colour by region

Nodes and edges share one table (column `kind`); the edge layer looks up node positions by id, so
an edit that moves nodes must keep edges attached (checked by scripts/nodelink_report.py).

Run: .venv/bin/python scripts/make_nodelink_tasks.py
"""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets.nosync" / "raw" / "openflights"
PROC = ROOT / "datasets.nosync" / "processed"
TASKS = ROOT / "tasks" / "dev"
N_TOP = 120
SEED = 0

REGION = {
    "United States": "North America", "Canada": "North America", "Mexico": "Latin America",
    "Brazil": "Latin America", "Colombia": "Latin America",
    "China": "East Asia", "Hong Kong": "East Asia", "Taiwan": "East Asia", "Japan": "East Asia", "South Korea": "East Asia",
    "India": "South & Southeast Asia", "Indonesia": "South & Southeast Asia", "Malaysia": "South & Southeast Asia",
    "Philippines": "South & Southeast Asia", "Singapore": "South & Southeast Asia", "Thailand": "South & Southeast Asia",
    "Qatar": "Middle East & Africa", "Saudi Arabia": "Middle East & Africa", "United Arab Emirates": "Middle East & Africa",
    "Israel": "Middle East & Africa", "Egypt": "Middle East & Africa", "South Africa": "Middle East & Africa",
    "Turkey": "Europe", "Russia": "Europe", "Australia": "Oceania",
}
for c in ["Austria", "Belgium", "Czech Republic", "Denmark", "Finland", "France", "Germany", "Greece", "Ireland", "Italy",
          "Netherlands", "Norway", "Portugal", "Spain", "Sweden", "Switzerland", "United Kingdom"]:
    REGION[c] = "Europe"


def build(name: str = "airport_network", layout: str = "spring") -> tuple[pd.DataFrame, dict]:
    ap = pd.read_parquet(PROC / "openflights_airports" / "data.parquet")
    top = ap.nlargest(N_TOP, "degree").copy()
    cols = ["airline", "airline_id", "src", "src_id", "dst", "dst_id", "codeshare", "stops", "equip"]
    r = pd.read_csv(RAW / "routes.dat", header=None, names=cols, na_values="\\N").dropna(subset=["src_id", "dst_id"])
    r[["src_id", "dst_id"]] = r[["src_id", "dst_id"]].astype(int)
    ids = set(top.airport_id)
    r = r[r.src_id.isin(ids) & r.dst_id.isin(ids)]
    e = pd.DataFrame(np.sort(r[["src_id", "dst_id"]].to_numpy(), axis=1), columns=["a", "b"]).query("a != b")
    e = e.value_counts().reset_index(name="routes")

    G = nx.Graph()
    G.add_nodes_from(top.airport_id)
    G.add_weighted_edges_from(e[["a", "b", "routes"]].to_numpy())
    if layout == "kk":  # Kamada-Kawai (common default): groups blur together
        pos = nx.kamada_kawai_layout(G)
    else:
        pos = nx.spring_layout(G, seed=SEED, k=0.05, iterations=200, weight="weight")  # route-weighted pull -> dense hub core
    xy = np.array([pos[i] for i in top.airport_id])
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)) * 100  # layout units 0..100

    nodes = pd.DataFrame({
        "id": "n" + top.airport_id.astype(str), "kind": "node", "iata": top.iata.values, "name": top.name.values,
        "country": top.country.values, "region": top.country.map(REGION).values, "degree": top.degree.values,
        "x": xy[:, 0].round(4), "y": xy[:, 1].round(4), "src": None, "dst": None, "routes": np.nan,
    })
    assert nodes.region.notna().all(), nodes[nodes.region.isna()].country.unique()
    edges = pd.DataFrame({
        "id": "e" + e.a.astype(str) + "_" + e.b.astype(str), "kind": "edge", "iata": None, "name": None,
        "country": None, "region": None, "degree": np.nan, "x": np.nan, "y": np.nan,
        "src": "n" + e.a.astype(str), "dst": "n" + e.b.astype(str), "routes": e.routes.astype(float),
    })
    df = pd.concat([nodes, edges], ignore_index=True)

    def fld(role, dtype, desc, agg=False, rescale=False, jitter=False):
        return {"role": role, "dtype": dtype, "description": desc, "may_aggregate": agg, "may_rescale": rescale, "may_jitter": jitter}

    meta = {
        "source": "OpenFlights airports.dat + routes.dat (2014); top-120 airports by route degree; layout = networkx spring_layout(seed=0)",
        "license": "ODbL", "domain": "air transport network", "chart_type": "node-link (force-directed)", "id_field": "id",
        "fields": {
            "id": fld("identifier", "str", "node id 'n<airport_id>' or edge id 'e<a>_<b>'"),
            "kind": fld("category", "str", "'node' or 'edge' row"),
            "iata": fld("identifier", "str", "airport code (nodes)"),
            "name": fld("identifier", "str", "airport name (nodes)"),
            "country": fld("category", "str", "(nodes)", agg=True),
            "region": fld("category", "str", "world region (nodes)", agg=True),
            "degree": fld("relation", "int", "routes touching the airport in the full network (nodes)", agg=True),
            "x": fld("layout", "float", "force-directed layout coordinate; carries NO data meaning, may be re-laid-out", rescale=True, jitter=True),
            "y": fld("layout", "float", "force-directed layout coordinate; carries NO data meaning, may be re-laid-out", rescale=True, jitter=True),
            "src": fld("relation", "str", "edge source node id (edges)"),
            "dst": fld("relation", "str", "edge target node id (edges)"),
            "routes": fld("measure", "float", "number of airline routes on this airport pair (edges)", agg=True),
        },
        "name": name, "n_rows": int(len(df)), "n_nodes": int(len(nodes)), "n_edges": int(len(edges)),
    }
    if layout == "kk":
        meta["source"] = meta["source"].replace("spring_layout(seed=0)", "kamada_kawai_layout")
    out = PROC / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "data.parquet", index=False)
    (out / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=110))
    print(f"{name}: {len(nodes)} nodes, {len(edges)} edges")
    return df, meta


def nodelink_spec(node_enc_extra: dict | None = None) -> dict:
    lookup = lambda key, a: {"lookup": key, "from": {"data": {"name": "table"}, "key": "id", "fields": ["x", "y"]}, "as": a}
    noaxis = {"axis": None, "scale": {"domain": [-2, 102], "nice": False, "zero": False}}
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "width": 500, "height": 500, "background": "white", "data": {"name": "table"},
        "layer": [
            {"transform": [{"filter": "datum.kind === 'edge'"}, lookup("src", ["sx", "sy"]), lookup("dst", ["tx", "ty"])],
             "mark": {"type": "rule", "strokeWidth": 0.5, "opacity": 0.25, "color": "#888"},
             "encoding": {"x": {"field": "sx", "type": "quantitative", **noaxis},
                          "y": {"field": "sy", "type": "quantitative", **noaxis},
                          "x2": {"field": "tx"}, "y2": {"field": "ty"}}},
            {"transform": [{"filter": "datum.kind === 'node'"}],
             "mark": {"type": "circle", "size": 150, "opacity": 0.9, "stroke": "white", "strokeWidth": 0.5},
             "encoding": {"x": {"field": "x", "type": "quantitative", **noaxis},
                          "y": {"field": "y", "type": "quantitative", **noaxis},
                          "tooltip": [{"field": "iata"}, {"field": "name"}, {"field": "country"}],
                          **(node_enc_extra or {})}},
        ],
        "config": {"view": {"stroke": None}},
    }


def write(task, spec):
    d = TASKS / task["id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "task.yaml").write_text(yaml.safe_dump(task, sort_keys=False, allow_unicode=True, width=110))
    (d / "spec.vl.json").write_text(json.dumps(spec, indent=2))
    print("wrote", d.relative_to(ROOT))


def main():
    df, meta = build()
    nodes = df[df.kind == "node"]
    hubs = nodes.nlargest(10, "degree").id.tolist()
    common = {"split": "dev", "probe": True, "author": "assistant", "dataset": "airport_network", "row_filter": None,
              "scope": "whole_chart", "eval": "nodelink"}

    write({
        "id": "probe13_network_hairball", **common,
        "request": "The middle of this network is a mess, a lot of airports overlap each other. Can you spread them out?",
        "annotated_intent": "declutter",
        "special_entities": {"source": "given", "kind": "must_stay_visible", "reason": "top-10 hubs by degree", "ids": hubs},
        "is_conflict": False, "position_semantics": "layout",
    }, nodelink_spec())

    write({
        "id": "probe14_network_regions", **common,
        "request": "I can't tell which airports belong to which part of the world. Can you group them by region?",
        "annotated_intent": "restyle",
        "special_entities": {"source": "given", "kind": "none", "reason": "", "ids": []},
        "is_conflict": False, "position_semantics": "layout",
    }, nodelink_spec())

    build("airport_network_kk", layout="kk")
    write({
        "id": "probe15_network_clusters", **{**common, "dataset": "airport_network_kk"},
        "request": "The clusters in the middle all blur together. Can you make the different groups easier to tell apart?",
        "annotated_intent": "group",
        "special_entities": {"source": "given", "kind": "none", "reason": "", "ids": []},
        "is_conflict": False, "position_semantics": "layout",
    }, nodelink_spec())

    # same network, vaguer request: the user does not say what "reasonable" means
    write({
        "id": "probe17_network_cluster_layout", **{**common, "dataset": "airport_network_kk"},
        "request": "The way the clusters are distributed in this network doesn't look reasonable. Can you fix it?",
        "annotated_intent": "group",
        "special_entities": {"source": "given", "kind": "none", "reason": "", "ids": []},
        "is_conflict": False, "position_semantics": "layout",
    }, nodelink_spec())

    # same network, the request names the desired outcome (clearer cluster boundaries)
    write({
        "id": "probe18_network_cluster_boundary", **{**common, "dataset": "airport_network_kk"},
        "request": "Can you make the boundary of each cluster clearer?",
        "annotated_intent": "group",
        "special_entities": {"source": "given", "kind": "none", "reason": "", "ids": []},
        "is_conflict": False, "position_semantics": "layout",
    }, nodelink_spec())


if __name__ == "__main__":
    main()
