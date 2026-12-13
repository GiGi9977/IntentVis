"""Do different wordings of the same need give the same inferred intent? Runs ONLY the intent step (no editing).

  .venv/bin/python scripts/paraphrase_intent.py tasks/dev/probe21_diamonds_counts --profile main --seeds 0 1
Phrasings are read from a text file (one per line) or the built-in list below.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.common import PROMPTS, _execute, load_task
from intentvis import pipeline as P
from intentvis.agent import IntentOut, load_agent
from intentvis.llm.client import Image, LLMClient, UserTurn

PHRASINGS = [
    "I can't see how many diamonds there are in each category. Can you fix that?",
    "Every cell is the same size, so I can't tell which categories have more diamonds.",
    "I don't want all the cells to be the same size.",
    "Can you show how much data there is in each cell?",
    "I can't tell which combinations are common and which are rare.",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--profile", default="main")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--phrasings", help="text file, one request per line")
    a = ap.parse_args()
    phr = Path(a.phrasings).read_text().splitlines() if a.phrasings else PHRASINGS
    base_task = load_task(Path(a.task))
    client = LLMClient(a.profile)
    agent = load_agent(Path(__file__).resolve().parents[1] / "agents" / "e2.yaml")
    instr = (PROMPTS / agent["prompts"]["understand"]).read_text()
    for q in phr:
        t = copy.copy(base_task); t.meta = {**base_task.meta, "request": q}
        ctx = P.build_context(t); png, _ = _execute(t.spec, t.df)
        print(f"\n### {q}")
        for s in a.seeds:
            o, _ = client.parse("paraphrase:understand", instr, [UserTurn([P.context_text(t, ctx), "CURRENT CHART:", Image(png)])],
                                IntentOut, sample_index=s)
            print(f" seed{s}: task={o.task} problems={[p.name for p in o.problems]} method={o.explicit_method}\n"
                  f"   core_need: {o.core_need}\n   goals: {[(g.primitive, g.subject) for g in o.goals]}")


if __name__ == "__main__":
    main()
