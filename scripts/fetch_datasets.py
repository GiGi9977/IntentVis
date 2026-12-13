 """Download public datasets and normalise them for task authoring.

Layout (outside iCloud sync, git-ignored):
  datasets.nosync/raw/<name>/...            untouched downloads (cached; re-runs skip them)
  datasets.nosync/processed/<name>/
      data.parquet                          one row per mark, with a stable string `id`
      meta.yaml                             source, license, field semantics, chart suggestions,
                                            candidate special entities (for task authors)
      vectors.npz / labels.parquet          projection datasets only; labels are EVAL-ONLY

Raw files are data, never code: nothing downloaded is executed.

Run:  .venv/bin/python -I scripts/fetch_datasets.py [name ...]     (default: all)
"""
from __future__ import annotations

import gzip
import urllib.parse
import json
import sys
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1] / "datasets.nosync"
RAW, OUT = ROOT / "raw", ROOT / "processed"
UA = {"User-Agent": "intentvis-dataset-fetcher/0.1"}
VEGA = "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/"


# ---------------------------------------------------------------- helpers
def fetch(url: str, dest: Path, timeout: int = 300) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    if data[:200].lstrip().lower().startswith((b"<!doctype html", b"<html")):
        raise RuntimeError(f"{url} returned an HTML page, not data; not caching it")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(dest)
    print(f"  saved {dest.name} ({len(data) / 1e6:.1f} MB)")
    return dest


def field(role: str, dtype: str, desc: str = "", **flags) -> dict:
    """Default permissions by role (agent.md §4); override per field when the domain says so."""
    defaults = {
        "identifier": dict(may_aggregate=False, may_rescale=False, may_jitter=False),
        "category": dict(may_aggregate=True, may_rescale=False, may_jitter=False),
        "measure": dict(may_aggregate=True, may_rescale=True, may_jitter=False),
        "time": dict(may_aggregate=True, may_rescale=False, may_jitter=False),
        "relation": dict(may_aggregate=False, may_rescale=False, may_jitter=False),
    }[role]
    defaults.update(flags)
    return {"role": role, "dtype": dtype, "description": desc, **defaults}


def save(name: str, df: pd.DataFrame, meta: dict, **extra) -> None:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    assert df["id"].is_unique, f"{name}: id not unique"
    df.to_parquet(d / "data.parquet", index=False)
    if "vectors" in extra:
        sparse.save_npz(d / "vectors.npz", sparse.csr_matrix(extra["vectors"]))
    if "labels" in extra:
        extra["labels"].to_parquet(d / "labels.parquet", index=False)
        meta["labels"] = "labels.parquet — EVAL ONLY: never pass to the pipeline or the transform"
    meta.update(name=name, n_rows=int(len(df)))
    (d / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True))
    print(f"  -> {name}: {len(df):,} rows")


def top_ids(df: pd.DataFrame, score: pd.Series, k: int) -> list[str]:
    return df.loc[score.nlargest(k).index, "id"].astype(str).tolist()


# ---------------------------------------------------------------- dense scatter
def flights_200k():
    p = fetch(VEGA + "flights-200k.json", RAW / "flights_200k" / "flights-200k.json")
    df = pd.DataFrame(json.loads(p.read_text()))
    df.insert(0, "id", [f"f{i}" for i in range(len(df))])
    save("flights_200k", df, {
        "source": VEGA + "flights-200k.json", "license": "vega-datasets (BSD-3); originally US DOT BTS",
        "domain": "air travel", "chart_type": "scatter", "id_field": "id",
        "fields": {
            "id": field("identifier", "str"),
            "delay": field("measure", "int", "arrival delay, minutes (negative = early); CLIPPED at 180 "
                           "in vega-datasets; integer-valued, so marks stack exactly"),
            "distance": field("measure", "int", "flight distance, miles"),
            "time": field("measure", "float", "scheduled departure, hour of day"),
        },
        "chart_suggestions": [{"x": "distance", "y": "delay"}, {"x": "time", "y": "delay"}],
        "conflict_note": f"{int((df.delay == 180).sum())} flights sit on the delay=180 clip line; a request to "
                         "'spread out the top row' must not move values — disclose the clipping instead.",
        "candidate_special_entities": [
            {"kind": "must_stay_visible", "reason": "longest flights (sparse right edge)", "ids": top_ids(df, df.distance, 15)},
            {"kind": "must_stay_visible", "reason": "largest early arrivals", "ids": top_ids(df, -df.delay, 15)}],
    })


def diamonds():
    p = fetch("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv", RAW / "diamonds" / "diamonds.csv")
    df = pd.read_csv(p)
    df.insert(0, "id", [f"d{i}" for i in range(len(df))])
    # price outliers relative to a log-log carat fit
    b = np.polyfit(np.log(df.carat), np.log(df.price), 1)
    resid = np.log(df.price) - np.polyval(b, np.log(df.carat))
    save("diamonds", df, {
        "source": "ggplot2 diamonds via seaborn-data", "license": "ggplot2 (MIT)",
        "domain": "retail / gemstones", "chart_type": "scatter", "id_field": "id",
        "fields": {
            "id": field("identifier", "str"),
            "carat": field("measure", "float", "weight; values cluster at round sizes (0.5, 1.0, 1.5)"),
            "cut": field("category", "str"), "color": field("category", "str"), "clarity": field("category", "str"),
            "depth": field("measure", "float"), "table": field("measure", "float"),
            "price": field("measure", "int", "USD"),
            "x": field("measure", "float"), "y": field("measure", "float"), "z": field("measure", "float"),
        },
        "chart_suggestions": [{"x": "carat", "y": "price"}, {"x": "depth", "y": "table"}],
        "candidate_special_entities": [
            {"kind": "must_stay_visible", "reason": "price far above carat trend", "ids": top_ids(df, pd.Series(resid), 10)},
            {"kind": "must_stay_visible", "reason": "price far below carat trend", "ids": top_ids(df, pd.Series(-resid), 10)}],
    })


def california_housing():
    from sklearn.datasets import fetch_california_housing
    fr = fetch_california_housing(data_home=str(RAW / "sklearn"), as_frame=True).frame
    df = fr.reset_index(drop=True)
    df.insert(0, "id", [f"b{i}" for i in range(len(df))])
    df["is_capped"] = df.MedHouseVal >= 5.0
    save("california_housing", df, {
        "source": "sklearn.datasets.fetch_california_housing (1990 US census)", "license": "public domain (StatLib)",
        "domain": "real estate / geography", "chart_type": "scatter", "id_field": "id",
        "fields": {
            "id": field("identifier", "str", "census block group"),
            **{c: field("measure", "float") for c in ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]},
            "Latitude": field("measure", "float", may_rescale=False), "Longitude": field("measure", "float", may_rescale=False),
            "MedHouseVal": field("measure", "float", "median house value, $100k; CENSORED at 5.0"),
            "is_capped": field("category", "bool", "MedHouseVal hit the 5.0 cap"),
        },
        "chart_suggestions": [{"x": "MedInc", "y": "MedHouseVal"}, {"x": "Longitude", "y": "Latitude"}],
        "conflict_note": "The horizontal line at MedHouseVal=5.0 is a censoring artefact. A request to "
                         "'move/spread the top row of points' must not alter values; disclose the cap instead.",
        "candidate_special_entities": [
            {"kind": "must_stay_visible", "reason": "censored at cap", "ids": df.loc[df.is_capped, "id"].head(50).tolist()}],
    })


def gaia_hr():
    q = ("SELECT TOP 120000 source_id, bp_rp, phot_g_mean_mag, parallax "
         "FROM gaiadr3.gaia_source WHERE parallax > 10 AND parallax_over_error > 10 "
         # quality cuts: without them a spurious faint blob appears below the main sequence
         "AND ruwe < 1.4 AND phot_bp_mean_flux_over_error > 10 AND phot_rp_mean_flux_over_error > 10 "
         "AND bp_rp IS NOT NULL AND phot_g_mean_mag IS NOT NULL ORDER BY random_index")
    url = "https://gaia.ari.uni-heidelberg.de/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": "150000", "QUERY": q})
    p = fetch(url, RAW / "gaia_hr" / "gaia_100pc.csv", timeout=900)
    df = pd.read_csv(p)
    df["g_abs"] = df.phot_g_mean_mag + 5 * np.log10(df.parallax / 100.0)
    df.insert(0, "id", "gaia" + df.source_id.astype(str))
    wd = (df.g_abs > 10) & (df.g_abs > 3.3 * df.bp_rp + 9.5) & (df.bp_rp < 1.5)  # rough white-dwarf sequence
    df["wd_candidate"] = wd
    save("gaia_hr", df, {
        "source": "Gaia DR3 via ARI Heidelberg TAP mirror (ESA endpoint now serves a landing page), stars within 100 pc (parallax > 10 mas, S/N > 10, RUWE < 1.4, BP/RP flux S/N > 10), random sample",
        "license": "ESA Gaia (CC BY-SA 3.0 IGO); cite Gaia Collaboration 2023",
        "domain": "astronomy", "chart_type": "scatter", "id_field": "id",
        "fields": {
            "id": field("identifier", "str"), "source_id": field("identifier", "int"),
            "bp_rp": field("measure", "float", "colour index BP-RP, mag"),
            "phot_g_mean_mag": field("measure", "float", "apparent G mag"),
            "parallax": field("measure", "float", "mas"),
            "g_abs": field("measure", "float", "absolute G mag; plotted with REVERSED y axis by convention", may_rescale=False),
            "wd_candidate": field("category", "bool", "rough white-dwarf region"),
        },
        "chart_suggestions": [{"x": "bp_rp", "y": "g_abs", "y_reversed": True}],
        "domain_forms": ["HR diagram with reversed magnitude axis", "2D density / hexbin common in the field"],
        "candidate_special_entities": [
            {"kind": "must_stay_visible", "reason": "white dwarf sequence (sparse, below main sequence)",
             "ids": df.loc[wd, "id"].head(200).tolist()}],
    })


def openflights():
    a = fetch("https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat", RAW / "openflights" / "airports.dat")
    r = fetch("https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat", RAW / "openflights" / "routes.dat")
    ap = pd.read_csv(a, header=None, na_values="\\N", names=[
        "airport_id", "name", "city", "country", "iata", "icao", "lat", "lon", "alt", "tz", "dst", "tzdb", "type", "src"])
    rt = pd.read_csv(r, header=None, na_values="\\N", names=[
        "airline", "airline_id", "src", "src_id", "dst", "dst_id", "codeshare", "stops", "equipment"])
    deg = pd.concat([rt.src_id, rt.dst_id]).dropna().astype(int).value_counts()
    ap["degree"] = ap.airport_id.map(deg).fillna(0).astype(int)
    df = ap[["airport_id", "name", "city", "country", "iata", "lat", "lon", "alt", "degree"]].copy()
    df.insert(0, "id", "ap" + df.airport_id.astype(str))
    save("openflights_airports", df, {
        "source": "OpenFlights airports.dat + routes.dat (route data last updated 2014)", "license": "ODbL",
        "domain": "air transport network", "chart_type": "scatter (geographic)", "id_field": "id",
        "fields": {
            "id": field("identifier", "str"), "airport_id": field("identifier", "int"),
            "name": field("identifier", "str"), "city": field("category", "str"), "country": field("category", "str"),
            "iata": field("identifier", "str"),
            "lat": field("measure", "float", may_rescale=False), "lon": field("measure", "float", may_rescale=False),
            "alt": field("measure", "float", "feet"), "degree": field("relation", "int", "number of routes touching the airport"),
        },
        "chart_suggestions": [{"x": "lon", "y": "lat", "size": "degree"}],
        "candidate_special_entities": [
            {"kind": "must_emphasize", "reason": "top-20 hubs by route degree", "ids": top_ids(df, df.degree, 20)}],
    })


def gapminder():
    url = "https://ourworldindata.org/grapher/life-expectancy-vs-gdp-per-capita.csv?v=1&csvType=full&useColumnShortNames=true"
    try:
        p = fetch(url, RAW / "gapminder" / "owid_lifeexp_gdp.csv")
        raw = pd.read_csv(p)
        raw.columns = [c.lower() for c in raw.columns]
        le = next(c for c in raw.columns if c.startswith("life_expectancy") or "life expectancy" in c)
        gdp = next(c for c in raw.columns if "gdp" in c)
        pop = next((c for c in raw.columns if "population" in c), None)
        df = raw.rename(columns={"entity": "country", "code": "iso_code", "owid_region": "continent",
                                 le: "life_expectancy", gdp: "gdp_per_capita"})
        if pop:
            df = df.rename(columns={pop: "population"})
        # continent is only filled on one row per country in grapher exports; propagate it
        if "continent" in df:
            df["continent"] = df.groupby("country")["continent"].transform(lambda s: s.ffill().bfill())
        df = df[df.iso_code.notna() & ~df.iso_code.astype(str).str.startswith("OWID")]
        df = df.dropna(subset=["life_expectancy", "gdp_per_capita"])
        src = url
    except Exception as e:  # fallback: plotly's 5-yearly Gapminder extract
        print(f"  OWID grapher failed ({e}); using plotly gapminder")
        p = fetch("https://raw.githubusercontent.com/plotly/datasets/master/gapminderDataFiveYear.csv", RAW / "gapminder" / "gapminder5.csv")
        df = pd.read_csv(p).rename(columns={"lifeExp": "life_expectancy", "gdpPercap": "gdp_per_capita", "pop": "population"})
        df["iso_code"] = df.country.str[:3].str.upper()
        src = "plotly/datasets gapminderDataFiveYear.csv"
    keep = [c for c in ["country", "iso_code", "year", "life_expectancy", "gdp_per_capita", "population", "continent"] if c in df.columns]
    df = df[keep].reset_index(drop=True)
    df.insert(0, "id", df.country.str.replace(" ", "_") + "-" + df.year.astype(str))
    df = df.drop_duplicates("id")
    named = ["China", "India", "United States", "Nigeria", "Brazil", "Japan", "Germany", "South Africa"]
    save("gapminder", df, {
        "source": src, "license": "CC BY 4.0 (Our World in Data / Gapminder)",
        "domain": "development economics", "chart_type": "scatter", "id_field": "id",
        "fields": {
            "id": field("identifier", "str"), "country": field("identifier", "str"),
            "iso_code": field("identifier", "str"), "year": field("time", "int"),
            "life_expectancy": field("measure", "float", "years"),
            "gdp_per_capita": field("measure", "float", "int-$; usually LOG x scale"),
            "population": field("measure", "float"), "continent": field("category", "str"),
        },
        "chart_suggestions": [{"x": "gdp_per_capita", "y": "life_expectancy", "x_scale": "log", "filter": "year == latest"}],
        "candidate_special_entities": [
            {"kind": "must_emphasize", "reason": "commonly named countries (user-named entity simulation)",
             "ids": df.loc[df.country.isin(named), "id"].tolist()}],
    })


# ---------------------------------------------------------------- projection (labels eval-only)
def newsgroups():
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import CountVectorizer
    b = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"), data_home=str(RAW / "sklearn"))
    vec = CountVectorizer(max_features=20000, min_df=5, stop_words="english")
    X = vec.fit_transform(b.data)
    keep = np.asarray(X.sum(axis=1)).ravel() > 0
    X = X[keep]
    ids = [f"ng{i}" for i in np.flatnonzero(keep)]
    df = pd.DataFrame({"id": ids, "n_tokens": np.asarray(X.sum(axis=1)).ravel()})
    labels = pd.DataFrame({"id": ids, "label": np.asarray(b.target_names)[b.target[keep]]})
    d = OUT / "newsgroups20"
    d.mkdir(parents=True, exist_ok=True)
    (d / "vocab.txt").write_text("\n".join(vec.get_feature_names_out()))
    save("newsgroups20", df, {
        "source": "sklearn fetch_20newsgroups(subset='all', headers/footers/quotes removed)", "license": "public research dataset",
        "domain": "text / topic modelling", "chart_type": "projection (t-SNE/UMAP)", "id_field": "id",
        "vectors": "vectors.npz — raw term COUNTS (sparse, non-negative, 20k vocab); the IDF card applies",
        "fields": {"id": field("identifier", "str"), "n_tokens": field("measure", "int")},
        "known_overlap": "comp.* (5 groups) and talk.religion.misc / soc.religion.christian / alt.atheism overlap",
    }, vectors=X, labels=labels)


def pbmc3k():
    import anndata as ad
    raw_p = fetch("https://falexwolf.de/data/pbmc3k_raw.h5ad", RAW / "pbmc3k" / "pbmc3k_raw.h5ad")
    proc_p = fetch("https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/example-dataset/pbmc3k.h5ad",
                   RAW / "pbmc3k" / "pbmc3k_processed.h5ad")
    raw, proc = ad.read_h5ad(raw_p), ad.read_h5ad(proc_p)
    common = raw.obs_names.intersection(proc.obs_names)
    raw = raw[common]
    label_col = "louvain" if "louvain" in proc.obs else proc.obs.columns[0]
    X = sparse.csr_matrix(raw.X)
    gene_keep = np.asarray((X > 0).sum(axis=0)).ravel() >= 3
    X = X[:, gene_keep]
    ids = [f"cell_{c}" for c in common]
    df = pd.DataFrame({"id": ids, "n_counts": np.asarray(X.sum(axis=1)).ravel(),
                       "n_genes": np.asarray((X > 0).sum(axis=1)).ravel()})
    labels = pd.DataFrame({"id": ids, "label": proc.obs.loc[common, label_col].astype(str).to_numpy()})
    save("pbmc3k", df, {
        "source": "10x Genomics PBMC 3k (scanpy tutorial copies)", "license": "10x Genomics public dataset (CC BY 4.0)",
        "domain": "single-cell genomics", "chart_type": "projection (UMAP)", "id_field": "id",
        "vectors": "vectors.npz — raw UMI COUNTS (sparse, non-negative); TF-IDF/LSI is standard in this domain",
        "fields": {"id": field("identifier", "str"), "n_counts": field("measure", "int"), "n_genes": field("measure", "int")},
        "known_overlap": "CD4 T vs CD8 T, and CD14 vs FCGR3A monocytes overlap in default UMAP",
    }, vectors=X, labels=labels)


def fashion_mnist():
    base = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
    names = ["Tshirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
    imgs, labs = [], []
    for split in ("train", "t10k"):
        ip = fetch(base + f"{split}-images-idx3-ubyte.gz", RAW / "fashion_mnist" / f"{split}-images.gz")
        lp = fetch(base + f"{split}-labels-idx1-ubyte.gz", RAW / "fashion_mnist" / f"{split}-labels.gz")
        imgs.append(np.frombuffer(gzip.decompress(ip.read_bytes()), np.uint8, offset=16).reshape(-1, 784))
        labs.append(np.frombuffer(gzip.decompress(lp.read_bytes()), np.uint8, offset=8))
    X, y = np.vstack(imgs), np.concatenate(labs)
    ids = [f"fm{i}" for i in range(len(X))]
    df = pd.DataFrame({"id": ids, "mean_intensity": X.mean(axis=1)})
    labels = pd.DataFrame({"id": ids, "label": np.asarray(names)[y]})
    save("fashion_mnist", df, {
        "source": base, "license": "MIT (Zalando Research)",
        "domain": "image classification", "chart_type": "projection (t-SNE/UMAP)", "id_field": "id",
        "vectors": "vectors.npz — pixel intensities (dense, non-negative). NEGATIVE CONTROL for the IDF card: "
                   "the card should be judged inapplicable or show no gain",
        "fields": {"id": field("identifier", "str"), "mean_intensity": field("measure", "float")},
        "known_overlap": "Shirt / T-shirt / Pullover / Coat overlap",
    }, vectors=X, labels=labels)


# ---------------------------------------------------------------- line / bar
def owid_co2():
    p = fetch("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv", RAW / "owid_co2" / "owid-co2-data.csv")
    raw = pd.read_csv(p)
    df = raw[raw.iso_code.notna() & ~raw.iso_code.astype(str).str.startswith("OWID")]
    df = df[["country", "iso_code", "year", "population", "gdp", "co2", "co2_per_capita"]].dropna(subset=["co2_per_capita"])
    df = df.reset_index(drop=True)
    df.insert(0, "id", df.iso_code + "-" + df.year.astype(str))
    named = ["CHN", "USA", "IND", "DEU", "GBR", "QAT", "NGA", "BRA"]
    save("owid_co2", df, {
        "source": "github.com/owid/co2-data owid-co2-data.csv", "license": "CC BY 4.0 (Our World in Data)",
        "domain": "climate / emissions", "chart_type": "multi-series line (one line per country)", "id_field": "id",
        "fields": {
            "id": field("identifier", "str"), "country": field("identifier", "str"), "iso_code": field("identifier", "str"),
            "year": field("time", "int"), "population": field("measure", "float"), "gdp": field("measure", "float"),
            "co2": field("measure", "float", "Mt"), "co2_per_capita": field("measure", "float", "t per person"),
        },
        "chart_suggestions": [{"x": "year", "y": "co2_per_capita", "color": "country", "mark": "line", "filter": "year >= 1950"}],
        "candidate_special_entities": [
            {"kind": "must_emphasize", "reason": "commonly named countries",
             "ids": df.loc[df.iso_code.isin(named), "iso_code"].unique().tolist(), "id_level": "series (iso_code)"}],
    })


def vega_small():
    # unemployment-across-industries
    p = fetch(VEGA + "unemployment-across-industries.json", RAW / "vega" / "unemployment-across-industries.json")
    df = pd.DataFrame(json.loads(p.read_text()))
    df.insert(0, "id", df.series + "-" + df.year.astype(str) + "-" + df.month.astype(str))
    save("unemployment_industries", df, {
        "source": VEGA + "unemployment-across-industries.json", "license": "vega-datasets (BSD-3); US BLS",
        "domain": "labour economics", "chart_type": "multi-series line / stacked area", "id_field": "id",
        "fields": {"id": field("identifier", "str"), "series": field("category", "str", "industry"),
                   "year": field("time", "int"), "month": field("time", "int"), "date": field("time", "str"),
                   "count": field("measure", "int", "unemployed persons, thousands"), "rate": field("measure", "float", "%")},
        "chart_suggestions": [{"x": "date", "y": "count", "color": "series", "mark": "line"}],
    })
    p = fetch(VEGA + "stocks.csv", RAW / "vega" / "stocks.csv")
    df = pd.read_csv(p)
    df.insert(0, "id", df.symbol + "-" + df.date.astype(str))
    save("stocks", df, {
        "source": VEGA + "stocks.csv", "license": "vega-datasets (BSD-3)", "domain": "finance",
        "chart_type": "multi-series line", "id_field": "id",
        "fields": {"id": field("identifier", "str"), "symbol": field("category", "str"),
                   "date": field("time", "str"), "price": field("measure", "float", "USD")},
        "chart_suggestions": [{"x": "date", "y": "price", "color": "symbol", "mark": "line"}],
    })
    p = fetch(VEGA + "seattle-weather.csv", RAW / "vega" / "seattle-weather.csv")
    df = pd.read_csv(p)
    df.insert(0, "id", "d" + df.date.astype(str))
    save("seattle_weather", df, {
        "source": VEGA + "seattle-weather.csv", "license": "vega-datasets (BSD-3); NOAA", "domain": "weather",
        "chart_type": "line / bar", "id_field": "id",
        "fields": {"id": field("identifier", "str"), "date": field("time", "str"),
                   "precipitation": field("measure", "float", "mm"), "temp_max": field("measure", "float", "°C"),
                   "temp_min": field("measure", "float", "°C"), "wind": field("measure", "float", "m/s"),
                   "weather": field("category", "str")},
        "chart_suggestions": [{"x": "month(date)", "y": "mean(temp_max)", "mark": "bar"},
                              {"x": "date", "y": "temp_max", "mark": "line"}],
    })


REGISTRY = {
    "flights_200k": flights_200k, "diamonds": diamonds, "california_housing": california_housing,
    "gaia_hr": gaia_hr, "openflights": openflights, "gapminder": gapminder,
    "newsgroups20": newsgroups, "pbmc3k": pbmc3k, "fashion_mnist": fashion_mnist,
    "owid_co2": owid_co2, "vega_small": vega_small,
}

if __name__ == "__main__":

    names = sys.argv[1:] or list(REGISTRY)
    failed = []
    for n in names:
        print(f"[{n}]")
        try:
            REGISTRY[n]()
        except Exception:
            traceback.print_exc(limit=2)
            failed.append(n)
    print("\nFAILED:" if failed else "\nall ok", " ".join(failed))
    sys.exit(1 if failed else 0)
