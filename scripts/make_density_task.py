"""probe16: flights scatter, the user asks for a colour gradient of overlap density to see the delay trend.

Run: .venv/bin/python scripts/make_density_task.py
"""
from __future__ import annotations

from make_probe_tasks import base_task, load, pad, scatter, special_from_meta, write


def main():
    df, m = load("flights_200k")
    write(base_task(
        "probe16_flights_density", "flights_200k",
        "Can you use a color gradient to show how dense the overlapping points are, so I can see the overall delay trend?",
        "trend",
        eval_mode="manual",
        special={"source": "given", "kind": "must_stay_visible", "reason": "longest flights",
                 "ids": special_from_meta(m, "longest flights")},
    ), scatter("distance", "delay", pad(df.distance.min(), df.distance.max()), pad(df.delay.min(), df.delay.max()),
               "Distance (miles)", "Arrival delay (min)"))


if __name__ == "__main__":
    main()
