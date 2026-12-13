"""Automatic results table: what the measured checks and the cost say, per condition.

  .venv/bin/python -m evaluation.report probe17_main_size probe19 probe22 --out outputs/auto_results

For every finished run (runs.nosync/<run>/<condition>/<task>/seed<k>/) it reads report.json and log.json:
  constraints_ok   no hard constraint (values/rows/edges/bars/panels ...) is FAIL in the final chart
  goals_pass       goal measures that PASS / measured at all (UNVERIFIED goals are not counted as passed)
  rounds           revision rounds used     tokens   input + output (reasoning included in output)
Writes <out>.csv (one row per run) and <out>.md (per condition, and per task x condition).
These are the SECONDARY results: they say whether the output is valid, not whether it matches the user's intent.
The primary result is the blind human rating (evaluation/rating_sheet.py, evaluation/analyze_ratings.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = {"values_preserved", "rows_preserved", "edges_preserved", "edges_attached", "node_size_kept", "lines_preserved",
               "bars_preserved", "bar_axis_zero", "panels_kept", "context_visible"}


def final_checks(rep: dict) -> list[dict]:
    if rep.get("checks"):
        return rep["checks"]
    rounds = rep.get("rounds") or []
    return rounds[-1]["checks"] if rounds else []


def rows(runs: list[str], model_contains: str = "") -> pd.DataFrame:
    out = []
    for run in runs:
        for rep_path in sorted((ROOT / "runs.nosync" / run).glob("E*/*/seed*/report.json")):
            d = rep_path.parent
            if not (d / "chart.png").exists() or not (d / "log.json").exists():
                continue
            log, rep = json.loads((d / "log.json").read_text()), json.loads(rep_path.read_text())
            if model_contains and model_contains not in str(log.get("model")):
                continue
            checks = final_checks(rep)
            cons = [c for c in checks if c["goal"] in CONSTRAINTS]
            goals = [c for c in checks if c["goal"] not in CONSTRAINTS]
            measured = [g for g in goals if g["status"] != "UNVERIFIED"]
            calls = log.get("calls", [])
            out.append({
                "run": run, "condition": log["condition"], "task": log["task"], "seed": log["seed"], "model": log.get("model"),
                "constraints_ok": all(c["status"] != "FAIL" for c in cons),
                "failed_constraints": ",".join(c["goal"] for c in cons if c["status"] == "FAIL"),
                "goals_total": len(goals), "goals_measured": len(measured),
                "goals_pass": sum(g["status"] == "PASS" for g in measured),
                "rounds": max(len(rep.get("rounds") or []) - 1, 0),
                "calls": len(calls),
                "tokens": sum((c.get("input_tokens") or 0) + (c.get("output_tokens") or 0) for c in calls),
                "render_ok": bool(log.get("ok")),
            })
    return pd.DataFrame(out)


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    s = g.agg(n=("seed", "size"), render_ok=("render_ok", "mean"), constraints_ok=("constraints_ok", "mean"),
              goals_measured=("goals_measured", "sum"), goals_pass=("goals_pass", "sum"),
              rounds=("rounds", "mean"), calls=("calls", "mean"), tokens=("tokens", "mean")).round(2)
    return s.reset_index()


def table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--model", default="gpt-5.5", help="only runs whose model name contains this ('' = all)")
    ap.add_argument("--out", default="outputs/auto_results")
    a = ap.parse_args()
    df = rows(a.runs, a.model)
    if df.empty:
        raise SystemExit("no finished runs found")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    md = ["## Per condition (all runs)\n", table(summarize(df, ["condition"])),
          "\n\n## Per task and condition\n", table(summarize(df, ["task", "condition"])),
          "\n\nFailed constraints (final chart):\n"]
    bad = df[~df.constraints_ok]
    md.append(table(bad[["condition", "task", "seed", "failed_constraints"]]) if len(bad) else "none")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
