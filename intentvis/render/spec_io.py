"""General Vega-Lite spec I/O used by baselines, the runner, and evaluation.

Specs that go to (or come from) the LLM never carry data: `data` is the placeholder
{"name": "table"}. We attach the authoritative rows ourselves before rendering, so a model
cannot alter data values by editing inline data (agent.md §2.2).
"""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
import queue

import numpy as np
import pandas as pd
import vl_convert as vlc

PLACEHOLDER = {"name": "table"}
ID_FIELD = "id"
# Transforms that collapse rows into groups (adding an id field would change the grouping).
GROUPING_KEYS = {"aggregate", "bin", "density", "regression", "loess", "quantile", "pivot", "fold", "timeUnit"}
# Transforms that drop or resample rows without grouping.
DROPPING_KEYS = {"filter", "sample"}
_AGG_KEYS = GROUPING_KEYS | DROPPING_KEYS


def strip_data(spec: dict) -> dict:
    s = copy.deepcopy(spec)
    s["data"] = dict(PLACEHOLDER)
    return s


def attach_data(spec: dict, df: pd.DataFrame) -> dict:
    """Replace any data reference by the authoritative rows. Nested `data` in layers is
    dropped so every view reads the same table."""
    s = copy.deepcopy(spec)

    def drop_nested(node):
        if isinstance(node, dict):
            for k in ("layer", "hconcat", "vconcat", "concat"):
                for child in node.get(k, []) or []:
                    child.pop("data", None)
                    drop_nested(child)
            if "spec" in node:
                node["spec"].pop("data", None)
                drop_nested(node["spec"])

    drop_nested(s)
    records = json.loads(df.to_json(orient="records", double_precision=10))
    # named "table" so layers can `lookup` into the same rows (e.g. node-link edges -> node positions)
    s["data"] = {"name": "table", "values": records}
    return s


def uses_row_changing_transform(spec: dict) -> list[str]:
    """Keys anywhere in the spec that can collapse, drop, or resample rows."""
    found: set[str] = set()

    def walk(n):
        if isinstance(n, dict):
            for k, v in n.items():
                if k in _AGG_KEYS and k != "filter":
                    found.add(k)
                if k == "transform":
                    for t in v or []:
                        found.update(set(t) & _AGG_KEYS)
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    walk(spec)
    return sorted(found)


def inject_description_id(spec: dict) -> dict:
    """Add `description: {field: id}` to unit encodings so scenegraph items carry row ids.
    Skipped when the spec groups rows (an extra field would change grouping); filters and
    samples are fine (e.g. an emphasis overlay layer filtered to a few rows)."""
    if set(uses_row_changing_transform(spec)) & GROUPING_KEYS:
        return spec
    s = copy.deepcopy(spec)
    desc = {"field": ID_FIELD, "type": "nominal"}

    def walk(n):
        if not isinstance(n, dict):
            return
        if "mark" in n:
            n.setdefault("encoding", {})
            n["encoding"].setdefault("description", desc)
        for k in ("layer", "hconcat", "vconcat", "concat"):
            for c in n.get(k, []) or []:
                walk(c)
        if "spec" in n:
            walk(n["spec"])

    walk(s)
    if "layer" in s and "mark" not in s:
        s.setdefault("encoding", {}).setdefault("description", desc)
    return s


def render(spec: dict, scale: float = 1.0) -> tuple[bytes, dict]:
    """PNG bytes and scenegraph for a spec with data attached. Raises on invalid specs."""
    png = vlc.vegalite_to_png(spec, scale=scale)
    sg = vlc.vegalite_to_scenegraph(spec)
    return png, sg


def validate(spec: dict) -> str | None:
    """Return an error message if the spec does not compile, else None."""
    try:
        vlc.vegalite_to_vega(spec)
        return None
    except Exception as e:  # vl-convert raises ValueError with the compiler message
        return str(e)[:2000]


# ---------------------------------------------------------------- rendering with a time limit
RENDER_TIMEOUT_S = 90


def _render_child(spec: dict, scale: float, q) -> None:
    try:
        q.put(("ok", vlc.vegalite_to_png(spec, scale=scale)))
    except Exception as e:  # noqa: BLE001 - report any renderer error to the parent
        q.put(("err", str(e)[:2000]))


def render_png_timed(spec: dict, timeout: float = RENDER_TIMEOUT_S, scale: float = 1.0) -> tuple[bytes | None, str | None]:
    """Render in a child process and give up after `timeout` seconds. Freely written specs can be
    prohibitively slow on large data (e.g. loess over all rows, or a constant layer repeated per row);
    a timeout is reported like a render error so the editor can choose a cheaper construction."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_render_child, args=(spec, scale, q), daemon=True)
    p.start()
    import time

    deadline = time.monotonic() + timeout
    while True:
        try:
            kind, val = q.get(timeout=1.0)
            break
        except queue.Empty:
            if not p.is_alive():  # child crashed without reporting
                return None, f"renderer process exited unexpectedly (code {p.exitcode})"
            if time.monotonic() < deadline:
                continue
        p.kill()
        p.join()
        return None, (f"Rendering did not finish within {timeout:.0f} s on {_n_rows(spec):,} rows. The spec is too expensive "
                      "for this data size (e.g. loess/regression/density over all rows, or a layer whose marks are "
                      "repeated once per data row). Use a cheaper construction that gives the same result.")
    p.join()
    return (val, None) if kind == "ok" else (None, val)


def _n_rows(spec: dict) -> int:
    vals = spec.get("data", {}).get("values")
    return len(vals) if isinstance(vals, list) else 0
