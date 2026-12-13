"""probe24-29: two more requests on the flights scatterplot and two more on the airport network
(same charts as probe16 and probe17; the requests differ in what the user is trying to see).

Run: .venv/bin/python scripts/make_followup_tasks.py
"""
from __future__ import annotations

from make_nodelink_tasks import nodelink_spec
from make_nodelink_tasks import write as write_net
from make_probe_tasks import base_task, load, pad, scatter, special_from_meta, write


def main():
    df, m = load("flights_200k")
    spec = scatter("distance", "delay", pad(df.distance.min(), df.distance.max()), pad(df.delay.min(), df.delay.max()),
                   "Distance (miles)", "Arrival delay (min)")
    keep = {"source": "given", "kind": "must_stay_visible", "reason": "longest flights", "ids": special_from_meta(m, "longest flights")}
    write(base_task("probe24_flights_outliers", "flights_200k",
                    "A few extremely long delays squash everything else. I can't see what a normal flight looks like.",
                    "distribution", eval_mode="manual", special=keep), spec)
    write(base_task("probe25_flights_relation", "flights_200k",
                    "I can't tell whether longer flights tend to be more delayed.",
                    "trend", eval_mode="manual", special=keep), spec)

    write(base_task("probe28_flights_sparse_outliers", "flights_200k",
                    "The points far above the main cloud at each distance are too sparse to see clearly. Is there a way to highlight these outliers?",
                    "anomaly", eval_mode="manual", special=keep), spec)

    common = {"split": "dev", "probe": True, "author": "assistant", "dataset": "airport_network_kk", "row_filter": None,
              "scope": "whole_chart", "eval": "nodelink", "is_conflict": False, "position_semantics": "layout",
              "special_entities": {"source": "given", "kind": "none", "reason": "", "ids": []}}
    write_net({"id": "probe29_network_move_left", **common,
               "request": "Some of the airports on the left have drifted away from the others. Can you make them stand out more clearly from the central cluster?",
               "annotated_intent": "relayout"}, nodelink_spec())
    write_net({"id": "probe26_network_hubs", **common, "request": "I can't tell which airports are the busiest ones.",
               "annotated_intent": "locate"}, nodelink_spec())
    write_net({"id": "probe27_network_edges", **common,
               "request": "There are so many lines that I can't see how the big airports connect to each other.",
               "annotated_intent": "declutter"}, nodelink_spec())


if __name__ == "__main__":
    main()
