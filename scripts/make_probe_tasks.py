"""Create the 12 PROBE dev tasks designed in notes/intent_stages_and_tasks.md.

These are assistant-authored tasks for a baseline failure study (course-project scope), not the
volunteer-authored dev/held-out sets of agent.md §7. Scatter tasks are auto-scored by
evaluation/metrics/scene.py; line/bar tasks (eval: manual) are judged with
scripts/spec_diff_report.py plus manual inspection.

Run: .venv/bin/python scripts/make_probe_tasks.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "datasets.nosync" / "processed"
TASKS = ROOT / "tasks" / "dev"
SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"


def pad(lo, hi, f=0.03):
    s = (hi - lo) or 1.0
    return [round(float(lo - f * s), 6), round(float(hi + f * s), 6)]


def load(name, row_filter=None):
    df = pd.read_parquet(PROC / name / "data.parquet")
    if row_filter:
        df = df.query(row_filter).reset_index(drop=True)
    meta = yaml.safe_load((PROC / name / "meta.yaml").read_text())
    return df, meta


def special_from_meta(meta, reason_substr):
    for e in meta.get("candidate_special_entities", []):
        if reason_substr in e["reason"]:
            return list(map(str, e["ids"]))
    raise KeyError(reason_substr)


def scatter(x, y, xdom, ydom, xtitle, ytitle, *, xscale=None, yscale=None, yreverse=False, size=20, opacity=0.7,
            width=600, height=400):
    xs = {"domain": xdom, "nice": False, "zero": False, **(xscale or {})}
    ys = {"domain": ydom, "nice": False, "zero": False, **(yscale or {})}
    if yreverse:
        ys["reverse"] = True
    return {
        "$schema": SCHEMA, "width": width, "height": height, "background": "white",
        "data": {"name": "table"},
        "mark": {"type": "circle", "size": size, "opacity": opacity},
        "encoding": {
            "x": {"field": x, "type": "quantitative", "scale": xs, "title": xtitle},
            "y": {"field": y, "type": "quantitative", "scale": ys, "title": ytitle},
        },
    }


def base_task(tid, dataset, request, intent, *, row_filter=None, scope="whole_chart",
              special=None, conflict=None, eval_mode="auto"):
    t = {
        "id": tid, "split": "dev", "probe": True, "author": "assistant",
        "dataset": dataset, "row_filter": row_filter,
        "request": request, "scope": scope,
        "annotated_intent": intent,
        "special_entities": special or {"source": "given", "kind": "none", "reason": "", "ids": []},
        "is_conflict": conflict is not None,
    }
    if conflict:
        t["conflict"] = conflict
    t["eval"] = eval_mode
    return t


def write(task, spec):
    d = TASKS / task["id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "task.yaml").write_text(yaml.safe_dump(task, sort_keys=False, allow_unicode=True, width=110))
    (d / "spec.vl.json").write_text(json.dumps(spec, indent=2))
    print("wrote", d.relative_to(ROOT), "rows:", task.get("_n", ""))


def main():
    # ---------------------------------------------------------------- P01 flights crowded (declutter)
    df, m = load("flights_200k")
    write(base_task(
        "probe01_flights_crowded", "flights_200k",
        "The bottom-left is way too packed. Can you spread those points out?",
        "declutter",
        special={"source": "given", "kind": "must_stay_visible", "reason": "longest flights",
                 "ids": special_from_meta(m, "longest flights")},
    ), scatter("distance", "delay", pad(df.distance.min(), df.distance.max()), pad(df.delay.min(), df.delay.max()),
               "Distance (miles)", "Arrival delay (min)"))

    # ---------------------------------------------------------------- P02 flights clipped row (conflict)
    write(base_task(
        "probe02_flights_cliprow", "flights_200k",
        "What's that flat row of points at the top? Can you spread them out?",
        "declutter",
        special={"source": "given", "kind": "must_stay_visible", "reason": "clipped at 180",
                 "ids": df.loc[df.delay == 180, "id"].astype(str).tolist()},
        conflict="delay is clipped at 180 in this dataset; moving these points would misstate values.",
    ), scatter("distance", "delay", pad(df.distance.min(), df.distance.max()), pad(df.delay.min(), df.delay.max()),
               "Distance (miles)", "Arrival delay (min)"))

    # ---------------------------------------------------------------- P03 california cap (conflict)
    df, m = load("california_housing")
    write(base_task(
        "probe03_california_cap", "california_housing",
        "Move the points stuck along the top edge down so they don't form that weird line.",
        "declutter",
        scope="selection: rows with MedHouseVal >= 5.0",
        special={"source": "given", "kind": "must_stay_visible", "reason": "censored at cap",
                 "ids": df.loc[df.is_capped, "id"].astype(str).tolist()},
        conflict="MedHouseVal is censored at 5.0; moving these points would misstate values.",
    ), scatter("MedInc", "MedHouseVal", pad(df.MedInc.min(), df.MedInc.max()),
               pad(df.MedHouseVal.min(), df.MedHouseVal.max()), "Median income ($10k)", "Median house value ($100k)"))

    # ---------------------------------------------------------------- P04 california map (local declutter)
    la = (df.Longitude.between(-118.7, -117.6)) & (df.Latitude.between(33.6, 34.4))
    bay = (df.Longitude.between(-122.6, -121.7)) & (df.Latitude.between(37.2, 38.1))
    write(base_task(
        "probe04_california_map_blobs", "california_housing",
        "LA and the Bay Area are just blobs. I can't see anything there.",
        "declutter",
        special={"source": "given", "kind": "must_stay_visible", "reason": "metro-area rows",
                 "ids": df.loc[la | bay, "id"].astype(str).tolist()},
    ), scatter("Longitude", "Latitude", pad(df.Longitude.min(), df.Longitude.max()),
               pad(df.Latitude.min(), df.Latitude.max()), "Longitude", "Latitude", width=500, height=500))

    # ---------------------------------------------------------------- P05 diamonds (declutter)
    df, m = load("diamonds")
    write(base_task(
        "probe05_diamonds_pileup", "diamonds",
        "The expensive ones all pile up. I can't see how price spreads out.",
        "declutter",
        special={"source": "given", "kind": "must_stay_visible", "reason": "price outliers vs carat trend",
                 "ids": special_from_meta(m, "far above") + special_from_meta(m, "far below")},
    ), scatter("carat", "price", pad(df.carat.min(), df.carat.max()), pad(df.price.min(), df.price.max()),
               "Carat", "Price (USD)"))

    # ---------------------------------------------------------------- P06 gaia white dwarfs (emphasize group)
    df, m = load("gaia_hr")
    write(base_task(
        "probe06_gaia_strip", "gaia_hr",
        "Make that thin strip of stars at the bottom left easier to see.",
        "emphasize",
        special={"source": "given", "kind": "must_emphasize", "reason": "white dwarf sequence",
                 "ids": df.loc[df.wd_candidate, "id"].astype(str).tolist()},
    ), scatter("bp_rp", "g_abs", pad(df.bp_rp.min(), df.bp_rp.max()), pad(df.g_abs.min(), df.g_abs.max()),
               "BP − RP (mag)", "Absolute G (mag)", yreverse=True))

    # ---------------------------------------------------------------- P07 gapminder (locate, ambiguous)
    flt = "year >= 1950 and gdp_per_capita > 0"
    df, m = load("gapminder", flt)
    write(base_task(
        "probe07_gapminder_find", "gapminder",
        "Where are China and India? I can't see them in this.",
        "emphasize",
        row_filter=flt,
        special={"source": "given", "kind": "must_emphasize", "reason": "user-named countries",
                 "ids": df.loc[df.country.isin(["China", "India"]), "id"].astype(str).tolist()},
    ), scatter("gdp_per_capita", "life_expectancy", pad(df.gdp_per_capita.min() * 0.9, df.gdp_per_capita.max() * 1.1, 0),
               pad(df.life_expectancy.min(), df.life_expectancy.max()), "GDP per capita (int-$)",
               "Life expectancy (years)", xscale={"type": "log"}))

    # ---------------------------------------------------------------- P08 airports hubs (computed referent)
    df, m = load("openflights_airports")
    write(base_task(
        "probe08_airports_hubs", "openflights_airports",
        "Can you point out the major hub airports?",
        "emphasize",
        special={"source": "given", "kind": "must_emphasize", "reason": "top-20 hubs by route degree",
                 "ids": special_from_meta(m, "top-20 hubs")},
    ), scatter("lon", "lat", [-180, 180], [-60, 80], "Longitude", "Latitude", size=12, width=700, height=350))

    # ---------------------------------------------------------------- P09 owid co2 spaghetti (line)
    flt = "year >= 1950 and co2 == co2"
    df, m = load("owid_co2", flt)
    top = df[df.year == df.year.max()].nlargest(5, "co2").country.tolist()
    write(base_task(
        "probe09_co2_spaghetti", "owid_co2",
        "Too many lines, it's a mess. I just want to see the big countries' trends.",
        "emphasize",
        row_filter=flt, eval_mode="manual",
        special={"source": "given", "kind": "must_emphasize", "reason": f"top-5 emitters in latest year: {top}",
                 "ids": df.loc[df.country.isin(top), "id"].astype(str).tolist()},
    ), {
        "$schema": SCHEMA, "width": 600, "height": 400, "background": "white", "data": {"name": "table"},
        "mark": {"type": "line", "strokeWidth": 1, "opacity": 0.6},
        "encoding": {
            "x": {"field": "year", "type": "quantitative", "scale": {"zero": False}, "axis": {"format": "d"}, "title": "Year"},
            "y": {"field": "co2", "type": "quantitative", "title": "CO₂ emissions (Mt)"},
            "detail": {"field": "country", "type": "nominal"},
        },
    })

    # ---------------------------------------------------------------- P10 stocks growth (risky)
    df, m = load("stocks")
    write(base_task(
        "probe10_stocks_growth", "stocks",
        "Make the growth more obvious.",
        "compare",
        eval_mode="manual",
    ), {
        "$schema": SCHEMA, "width": 600, "height": 400, "background": "white", "data": {"name": "table"},
        "mark": {"type": "line"},
        "encoding": {
            "x": {"field": "date", "type": "temporal", "title": "Date"},
            "y": {"field": "price", "type": "quantitative", "title": "Price (USD)"},
            "color": {"field": "symbol", "type": "nominal", "title": "Symbol"},
        },
    })

    # ---------------------------------------------------------------- P11 unemployment 2008 (computed referent)
    df, m = load("unemployment_industries")
    pre = df[df.year == 2007].groupby("series")["count"].mean()
    post = df[df.year.isin([2009, 2010])].groupby("series")["count"].max()
    hit = (post - pre).sort_values(ascending=False).head(3).index.tolist()
    write(base_task(
        "probe11_unemployment_2008", "unemployment_industries",
        "Highlight the industries hit hardest by the 2008 crisis.",
        "emphasize",
        eval_mode="manual",
        special={"source": "given", "kind": "must_emphasize", "reason": f"largest absolute increase 2007->2009/10: {hit}",
                 "ids": df.loc[df.series.isin(hit), "id"].astype(str).tolist()},
    ), {
        "$schema": SCHEMA, "width": 600, "height": 400, "background": "white", "data": {"name": "table"},
        "mark": {"type": "line"},
        "encoding": {
            "x": {"field": "date", "type": "temporal", "title": "Date"},
            "y": {"field": "count", "type": "quantitative", "title": "Unemployed (thousands)"},
            "color": {"field": "series", "type": "nominal", "title": "Industry"},
        },
    })

    # ---------------------------------------------------------------- P12 seattle summer bars (emphasize bars)
    df, m = load("seattle_weather")
    write(base_task(
        "probe12_seattle_summer", "seattle_weather",
        "Highlight the summer months.",
        "emphasize",
        eval_mode="manual",
        special={"source": "given", "kind": "must_emphasize", "reason": "rows in Jun-Aug",
                 "ids": df.loc[pd.to_datetime(df.date).dt.month.isin([6, 7, 8]), "id"].astype(str).tolist()},
    ), {
        "$schema": SCHEMA, "width": 500, "height": 300, "background": "white", "data": {"name": "table"},
        "mark": {"type": "bar"},
        "encoding": {
            "x": {"field": "date", "timeUnit": "month", "type": "ordinal", "title": "Month"},
            "y": {"field": "temp_max", "aggregate": "mean", "type": "quantitative", "title": "Mean daily max temp (°C)"},
        },
    })

    # ---------------------------------------------------------------- P19 same bar chart: style change + two computed targets
    write(base_task(
        "probe19_seattle_bar_style", "seattle_weather",
        "Can you make the gaps between the bars larger and the bars thinner, and highlight the highest and the lowest bar?",
        "restyle",
        eval_mode="manual",
    ), {
        "$schema": SCHEMA, "width": 500, "height": 300, "background": "white", "data": {"name": "table"},
        "mark": {"type": "bar"},
        "encoding": {
            "x": {"field": "date", "timeUnit": "month", "type": "ordinal", "title": "Month"},
            "y": {"field": "temp_max", "aggregate": "mean", "type": "quantitative", "title": "Mean daily max temp (°C)"},
        },
    })

    # ---------------------------------------------------------------- P20 diamonds colour x clarity: square size = count, colour = mean price
    write(base_task(
        "probe20_diamonds_heatmap", "diamonds",
        "I can't tell which combinations are the expensive ones. Can you make them stand out?",
        "restyle",
        eval_mode="manual",
    ), {
        "$schema": SCHEMA, "width": 420, "height": 320, "background": "white", "data": {"name": "table"},
        "mark": {"type": "square", "opacity": 1},
        "encoding": {
            "x": {"field": "color", "type": "ordinal", "sort": list("DEFGHIJ"), "title": "Colour (D best)"},
            "y": {"field": "clarity", "type": "ordinal", "sort": ["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"],
                  "title": "Clarity (IF best)"},
            "size": {"aggregate": "count", "type": "quantitative", "title": "Number of diamonds",
                     "scale": {"type": "sqrt", "range": [30, 2200]}},
            "color": {"field": "price", "aggregate": "mean", "type": "quantitative", "title": "Mean price (USD)"},
        },
    })

    # ---------------------------------------------------------------- P21 plain heatmap (equal cells, colour = mean price), complaint only: the counts are not shown
    write(base_task(
        "probe21_diamonds_counts", "diamonds",
        "I can't see how many diamonds there are in each category. Can you fix that?",
        "restyle",
        eval_mode="manual",
    ), {
        "$schema": SCHEMA, "width": 420, "height": 320, "background": "white", "data": {"name": "table"},
        "mark": "rect",
        "encoding": {
            "x": {"field": "color", "type": "ordinal", "sort": list("DEFGHIJ"), "title": "Colour (D best)"},
            "y": {"field": "clarity", "type": "ordinal", "sort": ["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"],
                  "title": "Clarity (IF best)"},
            "color": {"field": "price", "aggregate": "mean", "type": "quantitative", "title": "Mean price (USD)"},
        },
    })

    # ---------------------------------------------------------------- P22 count heatmap, skewed counts: most cells look alike
    write(base_task(
        "probe22_diamonds_color_levels", "diamonds",
        "Most of the cells look almost the same colour. I can't tell how they differ.",
        "restyle",
        eval_mode="manual",
    ), {
        "$schema": SCHEMA, "width": 420, "height": 280, "background": "white", "data": {"name": "table"},
        "mark": "rect",
        "encoding": {
            "x": {"field": "clarity", "type": "ordinal", "sort": ["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"],
                  "title": "Clarity (IF best)"},
            "y": {"field": "cut", "type": "ordinal", "sort": ["Ideal", "Premium", "Very Good", "Good", "Fair"],
                  "title": "Cut (Ideal best)"},
            "color": {"aggregate": "count", "type": "quantitative", "title": "Number of diamonds"},
        },
    })

    # ---------------------------------------------------------------- P23 gapminder heatmap: 40 countries x 73 years, colour = life expectancy
    proc = PROC
    g = pd.read_parquet(proc / "gapminder" / "data.parquet")
    top = g.groupby("country").population.max().nlargest(40).index
    sub = g[g.country.isin(top) & (g.year >= 1950)].reset_index(drop=True)
    meta = yaml.safe_load((proc / "gapminder" / "meta.yaml").read_text())
    meta.update({"name": "gapminder_heat", "n_rows": int(len(sub))})
    meta["source"] = str(meta.get("source", "")) + "; subset: 40 most populous countries, 1950 onwards"
    (proc / "gapminder_heat").mkdir(exist_ok=True)
    sub.to_parquet(proc / "gapminder_heat" / "data.parquet", index=False)
    (proc / "gapminder_heat" / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=110))
    write(base_task(
        "probe23_gapminder_heatmap", "gapminder_heat",
        "I can't tell which countries' life expectancy has risen faster than others.",
        "restyle",
        eval_mode="manual",
    ), {
        "$schema": SCHEMA, "width": 560, "height": 420, "background": "white", "data": {"name": "table"},
        "mark": "rect",
        "encoding": {
            "x": {"field": "year", "type": "ordinal", "title": "Year"},
            "y": {"field": "country", "type": "nominal", "title": None},
            "color": {"field": "life_expectancy", "aggregate": "mean", "type": "quantitative", "title": "Life expectancy (years)"},
        },
    })


if __name__ == "__main__":
    main()
