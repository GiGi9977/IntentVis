"""Run a chart-editing agent on ANY chart: Vega-Lite spec + data file + one-sentence request.

  .venv/bin/python scripts/run_agent.py --agent agents/e2.yaml \
      --spec chart.vl.json --data data.csv --request "Make the clusters easier to tell apart" \
      [--meta fields.yaml] [--out outputs/agent_run]

Inputs
  --spec     Vega-Lite v5 spec of the existing chart (its "data" is replaced by --data)
  --data     rows as .csv / .parquet / .json; an `id` column is added if missing
  --meta     optional field metadata (same format as datasets.nosync/processed/*/meta.yaml);
             improves the data context (field roles, units, clipping notes)
  --request  the user's modification request
Outputs (in --out)
  spec.vl.json  edited spec (placeholder data)     chart.png  rendered result
  report.json   intent, goals, retrieved cards, measured checks per round, LLM calls/tokens
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from intentvis.agent import load_agent, make_task, run_agent  # noqa: E402
from intentvis.llm.client import LLMClient, records_to_dicts  # noqa: E402
from intentvis.render.spec_io import strip_data  # noqa: E402


def read_rows(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".json":
        return pd.read_json(path)
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--request", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--profile", default=None, help="override the agent's model_profile")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    agent = load_agent(a.agent)
    spec = strip_data(json.loads(Path(a.spec).read_text()))
    meta = yaml.safe_load(Path(a.meta).read_text()) if a.meta else None
    task = make_task(spec, read_rows(Path(a.data)), a.request, meta)
    client = LLMClient(a.profile or agent.get("model_profile"))
    res = run_agent(task, client, agent, sample_index=a.seed)

    out = Path(a.out or ROOT / "outputs" / f"agent_{agent['name']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.vl.json").write_text(json.dumps(res.final_spec, indent=1))
    if res.final_png:
        (out / "chart.png").write_bytes(res.final_png)
    report = dict(res.report or {}, ok=res.ok, calls=records_to_dicts(res.calls))
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    checks = report.get("checks", [])
    print(f"{agent['name']}: ok={res.ok}  -> {out}")
    for c in checks:
        print(f"  {c['status']:10s} {c['goal']}" + (f" = {c['value']}" if c.get("value") is not None else "") + f"  ({c['detail']})")


if __name__ == "__main__":
    main()
