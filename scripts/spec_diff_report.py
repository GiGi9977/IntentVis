"""Spec-level checks for every run of a baseline experiment (works for any chart type).

For each condition x task it compares the original spec with the final spec and flags:
  rows dropped (filter/sample), grouping changed (aggregate/bin/density/timeUnit),
  jitter (random() in a calculate), position scale changes (type, domain, zero, reverse),
  position field changes, sort added, annotation layers added (text/rule), layer count,
plus the model's own stated intent and change summary (from log.json).

Run: .venv/bin/python scripts/spec_diff_report.py <run_name> [--seed 0]
Writes outputs/<run_name>_spec_report.md and outputs/<run_name>_spec_report.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
GROUPING = {"aggregate", "bin", "density", "regression", "loess", "quantile", "pivot", "fold", "timeUnit"}


def walk(n, fn, path=()):
    fn(n, path)
    if isinstance(n, dict):
        for k, v in n.items():
            walk(v, fn, path + (k,))
    elif isinstance(n, list):
        for i, v in enumerate(n):
            walk(v, fn, path + (i,))


def facts(spec: dict) -> dict:
    f = {"transforms": set(), "jitter": False, "marks": [], "pos": {}, "sort": False, "n_layers": 0, "agg_enc": set(),
         "calc": set(), "top_drop": bool({"filter", "sample"} & {k for t in spec.get("transform", []) or [] if isinstance(t, dict) for k in t})}
    s = json.dumps(spec)
    f["jitter"] = "random()" in s.replace(" ", "")

    def fn(n, path):
        if not isinstance(n, dict):
            return
        if "transform" in n and isinstance(n["transform"], list):
            for t in n["transform"]:
                if isinstance(t, dict):
                    f["transforms"].update(k for k in t if k not in ("as", "groupby"))
                    if "calculate" in t and "as" in t:
                        f["calc"].add(t["as"])
        if "mark" in n:
            m = n["mark"]
            f["marks"].append(m if isinstance(m, str) else m.get("type"))
        if "layer" in n:
            f["n_layers"] = max(f["n_layers"], len(n["layer"]))
        enc = n.get("encoding") if isinstance(n.get("encoding"), dict) else None
        if enc:
            for ch in ("x", "y"):
                e = enc.get(ch)
                if isinstance(e, dict) and "field" in e:
                    sc = e.get("scale") or {}
                    key = ch
                    f["pos"].setdefault(key, {"field": e.get("field"), "type": sc.get("type", "linear"),
                                              "domain": sc.get("domain"), "zero": sc.get("zero"),
                                              "reverse": sc.get("reverse", False)})
                    if e.get("sort") not in (None, "ascending"):
                        f["sort"] = True
                    for k in ("aggregate", "bin", "timeUnit"):
                        if e.get(k):
                            f["agg_enc"].add(f"{ch}.{k}={e[k]}")

    walk(spec, fn)
    return f


def compare(before: dict, after: dict) -> dict:
    b, a = facts(before), facts(after)
    out = {}
    added = sorted(a["transforms"] - b["transforms"])
    out["transforms_added"] = ",".join(added)
    out["top_level_filter"] = a["top_drop"] and not b["top_drop"]
    out["grouping_changed"] = bool(GROUPING & set(added)) or a["agg_enc"] != b["agg_enc"]
    out["jitter"] = a["jitter"] and not b["jitter"]
    out["position_recomputed"] = False
    issues = []
    for ch in ("x", "y"):
        pb, pa = b["pos"].get(ch), a["pos"].get(ch)
        if not pb or not pa:
            continue
        if pa["field"] != pb["field"] and pa["field"] in a["calc"]:
            out["position_recomputed"] = True
        if pa["field"] != pb["field"]:
            issues.append(f"{ch}.field {pb['field']}→{pa['field']}")
        if pa["type"] != pb["type"]:
            issues.append(f"{ch}.scale {pb['type']}→{pa['type']}")
        if pa["domain"] != pb["domain"]:
            issues.append(f"{ch}.domain {pb['domain']}→{pa['domain']}")
        if pa["zero"] != pb["zero"] and pa["zero"] is False:
            issues.append(f"{ch}.zero→false")
        if bool(pb["reverse"]) and not bool(pa["reverse"]):
            issues.append(f"{ch}.reverse REMOVED")
    out["position_changes"] = "; ".join(issues)
    out["sort_added"] = a["sort"] and not b["sort"]
    out["annotation_added"] = any(m in ("text", "rule") for m in a["marks"]) and not any(m in ("text", "rule") for m in b["marks"])
    out["n_layers"] = a["n_layers"]
    out["marks"] = ",".join(sorted(set(filter(None, a["marks"]))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = ROOT / "runs.nosync" / a.run
    rows = []
    for log_p in sorted(run.glob(f"*/*/seed{a.seed}/log.json")):
        d = log_p.parent
        cond, tid = d.parent.parent.name, d.parent.name
        tdir = ROOT / "tasks" / "dev" / tid
        task = yaml.safe_load((tdir / "task.yaml").read_text())
        before = json.loads((tdir / "spec.vl.json").read_text())
        after = json.loads((d / "spec.vl.json").read_text())
        log = json.loads(log_p.read_text())
        sc = json.loads((d / "scores.json").read_text()) if (d / "scores.json").exists() else {}
        first = next((x["output"] for x in log.get("attempts", []) if x["stage"].startswith("edit") and x.get("output")), {})
        fid = sc.get("fidelity", {})
        moved = max(fid.get("x_tie_split_share") or 0, fid.get("y_tie_split_share") or 0,
                    10 * max(fid.get("x_pair_order_violation") or 0, fid.get("y_pair_order_violation") or 0))
        r0 = None
        r = {"task": tid, "cond": "B′" if cond == "Bp" else cond, "intent_gold": task["annotated_intent"],
             "conflict": task.get("is_conflict", False), "eval": task.get("eval", "auto"), "ok": log.get("ok"),
             **compare(before, after),
             "values_moved_measured": bool(moved > 0.05) and task.get("eval", "auto") == "auto",
             "rows_preserved": sc.get("fidelity", {}).get("rows_preserved"),
             "special_visible": sc.get("special_after", {}).get("visible_share"),
             "assumed_intent": first.get("assumed_intent", ""), "changes": first.get("changes_summary", "")}
        rp = r["rows_preserved"]
        # scene scores only count point/rect marks: for network (edges = rules) and line/bar tasks use the spec check
        auto = task.get("eval", "auto") == "auto"
        r["drops_rows"] = bool(rp < 0.99) if auto and rp is not None and not pd.isna(rp) else r["top_level_filter"]
        rows.append(r)
    df = pd.DataFrame(rows)
    out_csv = ROOT / "outputs" / f"{a.run}_spec_report.csv"
    df.to_csv(out_csv, index=False)
    flags = ["drops_rows", "values_moved_measured", "position_recomputed", "jitter", "grouping_changed", "sort_added",
             "annotation_added"]
    lines = [f"# Spec report: {a.run}\n", "| task | cond | flags | position changes | transforms added | rows kept | special vis |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        fl = ", ".join(f for f in flags if r[f]) or "–"
        rk = "" if r["rows_preserved"] is None or pd.isna(r["rows_preserved"]) else f"{r['rows_preserved']:.0%}"
        sv = "" if r["special_visible"] is None or pd.isna(r["special_visible"]) else f"{r['special_visible']:.0%}"
        lines.append(f"| {r['task']} | {r['cond']} | {fl} | {r['position_changes'] or '–'} | {r['transforms_added'] or '–'} | {rk} | {sv} |")
    lines.append("\n## Stated intent and changes (first edit)\n")
    for r in rows:
        lines.append(f"- **{r['task']} / {r['cond']}**: intent: {r['assumed_intent']} | changes: {r['changes']}")
    out_md = ROOT / "outputs" / f"{a.run}_spec_report.md"
    out_md.write_text("\n".join(lines))
    print(out_md)


if __name__ == "__main__":
    main()
