"""Show what the card retrieval returns for the probe tasks (no LLM calls).

The Categorize output (task, problems, explicit method) is HAND-SPECIFIED here from the task
annotations, to inspect retrieval on its own; in the pipeline it will come from the intent step.
Data properties (for the cards' applicability filters) come from the real DataContext.

Run: .venv/bin/python scripts/retrieval_demo.py   -> outputs/retrieval_demo.md
"""
from __future__ import annotations

from pathlib import Path

from baselines.common import load_task
from intentvis.pipeline import build_context
from intentvis.retrieval.index import query_from_context, retrieve

ROOT = Path(__file__).resolve().parents[1]
CASES = [  # task id, task, inferred problems, explicit method
    ("probe16_flights_density", "trend", ["hidden_pattern"], "density_color"),
    ("probe01_flights_crowded", "distribution", ["occlusion"], None),
    ("probe03_california_cap", "distribution", ["data_quality"], None),
    ("probe04_california_map_blobs", "distribution", ["occlusion"], None),
    ("probe12_seattle_summer", "compare", ["low_salience"], "highlight"),
    ("probe10_stocks_growth", "compare", ["scale"], None),
    ("probe13_network_hairball", "locate", ["occlusion"], "relayout"),
    ("probe15_network_clusters", "group", ["hidden_structure"], None),
]


def main():
    lines = ["# Retrieval demo (Categorize hand-specified; data properties measured)\n"]
    for tid, task, probs, method in CASES:
        t = load_task(ROOT / "tasks" / "dev" / tid)
        ctx = build_context(t)
        q = query_from_context(ctx, task=task, problems=probs, explicit_method=method, text=t.meta["request"])
        s = retrieve(q).summary()
        lines.append(f"## {tid}\n\n> {t.meta['request']}\n")
        lines.append(f"- query: chart={q.chart}, task={task}, problems={q.problems} "
                     f"method={method}")
        lines.append("- recommendations:")
        for r in s["recommendations"]:
            lines.append(f"  - **{r['id']}** (score {r['score']}; {', '.join(r['why'])}) → {r['operators']}")
        lines.append("- constraints: " + ("; ".join(f"{c['id']} forbids {c['forbids']}" for c in s["constraints"]) or "none"))
        lines.append("- operator shortlist: " + ", ".join(
            f"{o['name']} [{o['tier']}]" for o in s["operators"]) + "\n")
    out = ROOT / "outputs" / "retrieval_demo.md"
    out.write_text("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
