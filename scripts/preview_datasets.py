"""Render each processed scatter dataset with plain default styling + report its clutter.

This is the "before" state a user would ask to modify. Writes outputs/previews/<name>.png.
Run: .venv/bin/python scripts/preview_datasets.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from intentvis.render.vegalite import LayerStyle, ScatterStyle, build_scatter_spec, padded_domain, save_png, scene_from_spec
from intentvis.solver.raster import clutter_report, rasterize

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "datasets.nosync" / "processed"
OUT = ROOT / "outputs" / "previews"

# (dataset, x, y, transform) — transform maps df -> df with plotted columns
VIEWS = [
    ("flights_200k", "distance", "delay", None),
    ("diamonds", "carat", "price", None),
    ("california_housing", "MedInc", "MedHouseVal", None),
    ("california_housing", "Longitude", "Latitude", None),
    ("gaia_hr", "bp_rp", "g_abs", "reverse_y"),
    ("openflights_airports", "lon", "lat", None),
    ("gapminder", "log10_gdp_per_capita", "life_expectancy", "log_gdp"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, x, y, tf in VIEWS:
        d = PROC / name
        if not (d / "data.parquet").exists():
            print(f"skip {name} (not downloaded)")
            continue
        df = pd.read_parquet(d / "data.parquet")
        meta = yaml.safe_load((d / "meta.yaml").read_text())
        if tf == "log_gdp":
            df = df[df.gdp_per_capita > 0].copy()
            df["log10_gdp_per_capita"] = np.log10(df.gdp_per_capita)
        df = df.dropna(subset=[x, y]).reset_index(drop=True)
        ydom = padded_domain(df[y].to_numpy())
        if tf == "reverse_y":
            ydom = (ydom[1], ydom[0])
        style = ScatterStyle(x, y, padded_domain(df[x].to_numpy()), ydom, 600, 400,
                             [LayerStyle("context", "#4c78a8", 0.7, 20)])  # Vega-Lite defaults: opacity .7
        tag = f"{name}__{x}_vs_{y}"
        save_png(build_scatter_spec(df, style), str(OUT / f"{tag}.png"))

        specials = set()
        for e in meta.get("candidate_special_entities", []):
            specials |= set(map(str, e["ids"]))
        srows = np.flatnonzero(df["id"].astype(str).isin(specials).to_numpy())
        rep = clutter_report(rasterize(scene_from_spec(build_scatter_spec(df, style, bare=True)), 2), srows)
        sp = rep.get("special", {})
        rows.append({
            "view": tag, "n": len(df),
            "overdraw": round(rep["overdraw_ratio"], 1),
            "occluded": round(rep["occluded_fraction"], 3),
            "saturated": round(rep["saturation_fraction"], 3),
            "special_visible": f"{sum(sp.get('visible', []))}/{len(srows)}",
        })
        print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main()
