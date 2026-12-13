"""Condition × task × seed runner. Resumable: finished runs (scores.json present) are skipped.

  .venv/bin/python -m evaluation.run --conditions E1 E2 E3 --tasks 'tasks/dev/probe16_*' --seeds 0 \
      --profile smoke --name probe1

Output: runs.nosync/<name>/<condition>/<task>/seed<k>/
  spec.vl.json   final spec (placeholder data)      chart.png   final render
  log.json       calls (tokens, cost, latency), attempts, errors   scores.json   evaluation
and runs.nosync/<name>/summary.csv (one row per run).
"""
from __future__ import annotations

import argparse
import glob
import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from baselines.common import load_task
from evaluation.metrics.scene import render_for_eval, score
from intentvis.llm.client import LLMClient, records_to_dicts
from intentvis.render.spec_io import attach_data

ROOT = Path(__file__).resolve().parents[1]


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, list):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def run_one(cond: str, ccfg: dict, task, seed: int, client: LLMClient, out: Path, before, exec_retries: int) -> dict:
    t0 = time.perf_counter()
    if ccfg["impl"] != "agent":
        raise NotImplementedError(ccfg["impl"])
    from intentvis.agent import load_agent, run_agent  # agents/*.yaml: same definition as scripts/run_agent.py

    res = run_agent(task, client, load_agent(ROOT / ccfg["file"]), sample_index=seed)
    out.mkdir(parents=True, exist_ok=True)
    if getattr(res, "report", None):
        (out / "report.json").write_text(json.dumps(res.report, indent=1, default=str))
    (out / "spec.vl.json").write_text(json.dumps(res.final_spec, indent=1))
    if res.final_png:
        (out / "chart.png").write_bytes(res.final_png)
    log = {
        "condition": cond, "task": task.id, "seed": seed, "model": client.model, "ok": res.ok,
        "visual_rounds_used": res.visual_rounds_used, "n_cards": res.n_cards,
        "calls": records_to_dicts(res.calls),
        "attempts": [{"stage": a.stage, "error": a.error, "output": a.output} for a in res.attempts],
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (out / "log.json").write_text(json.dumps(log, indent=1, default=str))
    sc = score(task.spec, res.final_spec, task.df, task.special_ids, before=before, seed=seed)
    sc["ok"] = res.ok
    (out / "scores.json").write_text(json.dumps(sc, indent=1, default=str))
    return sc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "Bp"])
    ap.add_argument("--tasks", default="tasks/dev/*")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--profile", default=None, help="model profile in configs/models.yaml")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    ccfg_all = yaml.safe_load((ROOT / "configs" / "conditions.yaml").read_text())
    client = LLMClient(a.profile)
    run_dir = ROOT / "runs.nosync" / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(a), "model": client.model,
                                                     "conditions": ccfg_all}, indent=1))
    task_dirs = sorted(Path(p) for p in glob.glob(str(ROOT / a.tasks)) if (Path(p) / "task.yaml").exists())
    rows = []
    for td in task_dirs:
        task = load_task(td)
        before = None
        for cond in a.conditions:
            for seed in a.seeds:
                out = run_dir / cond / task.id / f"seed{seed}"
                if (out / "scores.json").exists():
                    sc = json.loads((out / "scores.json").read_text())
                else:
                    if before is None:
                        before = render_for_eval(attach_data(task.spec, task.df))
                    print(f"[{cond}] {task.id} seed{seed} ...", flush=True)
                    try:
                        sc = run_one(cond, ccfg_all["conditions"][cond], task, seed, client, out, before,
                                     ccfg_all.get("exec_retries", 2))
                    except Exception as e:
                        traceback.print_exc(limit=3)
                        out.mkdir(parents=True, exist_ok=True)
                        (out / "error.txt").write_text(traceback.format_exc())
                        sc = {"ok": False, "crash": str(e)[:300]}
                log = json.loads((out / "log.json").read_text()) if (out / "log.json").exists() else {"calls": []}
                calls = log.get("calls", [])
                rows.append({"condition": cond, "task": task.id, "seed": seed,
                             "n_calls": len(calls),
                             "input_tokens": sum(c["input_tokens"] for c in calls),
                             "output_tokens": sum(c["output_tokens"] for c in calls),
                             "reasoning_tokens": sum(c["reasoning_tokens"] for c in calls),
                             "cost_usd": (sum(c["cost_usd"] for c in calls) if calls and all(c["cost_usd"] is not None for c in calls) else None),
                             **flatten(sc)})
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "summary.csv", index=False)
    cols = [c for c in ["condition", "task", "ok", "fidelity.rows_preserved", "fidelity.y_pair_order_violation",
                        "clutter_before.indistinguishable", "clutter_after.indistinguishable",
                        "clutter_after.density_order", "special_after.visible_share", "n_calls", "input_tokens", "output_tokens"]
            if c in df.columns]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
