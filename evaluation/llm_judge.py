"""LLM-as-judge for intent alignment (supplement to evaluation/dimensions.py).

For each (task, seed) the judge sees the user's request, the original chart and the three
final charts (E1/E2/E3) in a shuffled, anonymous order, and scores each 1-5 on how well it
fulfils the request. Two passes with different orders per group (position-bias control).
Judge = the same gpt-5.5 "main" profile as the writer, so self-preference is possible;
this is disclosed, not corrected.

  .venv/bin/python -m evaluation.llm_judge plan_main1 plan_main2 plan_main3
"""
from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from pydantic import BaseModel, Field

from baselines.common import _execute, load_task
from intentvis.llm.client import Image, LLMClient, UserTurn

ROOT = Path(__file__).resolve().parents[1]
CONDS = ("E1", "E2", "E3")
SEEDS = (0, 1, 2, 3)

INSTRUCTIONS = """You are judging edits to a data visualization.
A user gave a vague request about an existing chart. You see the ORIGINAL chart and three
candidate edits labelled A, B and C (in arbitrary order). Judge only how well each candidate
fulfils the user's request, as the user would see it.

Score each candidate from 1 to 5:
5 = clearly does what the user asked and keeps the chart readable and truthful
4 = does what was asked with a minor problem
3 = partly does what was asked
2 = barely changes what the user cared about, or introduces a significant problem
1 = does not do what was asked, or breaks the chart

Do not reward decoration, and do not prefer a candidate because of its position. Give a one
sentence reason per candidate."""


# Normalised definitions, keyed by the task's annotated_intent. Only what is visible in the image.
CRITERIA = {
    "trend": """Intent: DENSITY (overlapping points) while the overall trend stays readable.
Definition: density = number of points in a local neighbourhood. A candidate satisfies the request when
(a) colour is an ordered scale (monotone lightness) that encodes local point count, so crowded regions and
sparse regions are visibly different; (b) the overall delay trend across distance can still be read;
(c) the colour scale is explained (legend or title). Deduct for colour that is categorical or unordered,
for a density scale that saturates so most of the plot has one colour, and for lost points.""",
    "anomaly": """Intent: OUTLIERS.
Definition: an outlier is a point far above the main cloud at its distance, i.e. above the upper Tukey fence
(Q3 + 1.5 x IQR of delay) among points of similar distance. In this data that is about 8.6% of all points
(roughly 20,000 of 231,000), present at every distance. A candidate satisfies the request when
(a) the highlighted set covers most of these outliers across the whole distance range, not only a few
extreme ones; (b) it does not highlight many points that are inside the main cloud; (c) highlighted points
are clearly distinguishable (colour or size) from the rest; (d) the non-highlighted points stay visible as
context. A candidate that highlights only a handful of extremes fails (a); one that highlights most of the
cloud fails (b).""",
    "group": """Intent: CLUSTERS in a node-link network.
Definition: a cluster is the set of nodes that share the same `region` label stored in the data (the same
grouping the evaluation uses). A good layout places nodes of one region close together, separates different
regions by visible gaps, keeps links visible, and makes region membership readable (colour, position or
label). A candidate satisfies the request when regions form compact, mutually separated, identifiable groups.
Node overlap: a node overlaps when its symbol touches another node's symbol. A measured overlap share is
given with each candidate.
Deduct for a hairball of links, regions still interleaved, or an essentially unchanged layout.""",
}


class Judgement(BaseModel):
    score_A: int = Field(ge=1, le=5)
    reason_A: str
    score_B: int = Field(ge=1, le=5)
    reason_B: str
    score_C: int = Field(ge=1, le=5)
    reason_C: str


def _img(path_or_bytes, h: int | None = None) -> Image:
    im = PILImage.open(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes).convert("RGB")
    if h and im.height > h:
        im = im.resize((int(im.width * h / im.height), h))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return Image(buf.getvalue())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out", default="outputs/llm_judge_v4")
    a = ap.parse_args()
    llm = LLMClient("main")
    # measured node-overlap share (evaluation/dimensions.py, dim E), shown to the judge for node-link tasks
    dim = pd.read_csv(ROOT / "outputs" / "dimensions.csv")
    dim = dim[dim.dim == "mark_overlap"].set_index(["run", "cond", "task", "seed"]).value
    rows = []
    for run in a.runs:
        task_dir = next((ROOT / "runs.nosync" / run / "E1").iterdir())
        task = task_dir.name
        t = load_task(ROOT / "tasks" / "dev" / task)
        orig, _ = _execute(t.spec, t.df)
        for seed in a.seeds:
            charts = {c: ROOT / f"runs.nosync/{run}/{c}/{task}/seed{seed}/chart.png" for c in CONDS}
            for p in range(a.passes):
                order = list(CONDS)
                random.Random(f"{task}-{seed}-{p}").shuffle(order)
                parts: list = [f"User request: {t.meta['request']}\n\nDefinition to apply:\n{CRITERIA[t.meta['annotated_intent']]}\n\nORIGINAL chart:", _img(orig)]
                for lab, c in zip("ABC", order):
                    note = ""
                    if t.meta["annotated_intent"] == "group":
                        v = dim.get((run, c, task, f"seed{seed}"))
                        note = f" (measured node overlap share: {v:.0%})" if v is not None and v == v else ""
                    parts += [f"Candidate {lab}{note}:", _img(charts[c])]
                j, _ = llm.parse("llm_judge", INSTRUCTIONS, [UserTurn(parts)], Judgement, sample_index=p)
                for lab, c in zip("ABC", order):
                    rows.append({"task": task, "seed": seed, "pass": p, "cond": c, "slot": lab,
                                 "score": getattr(j, f"score_{lab}"), "reason": getattr(j, f"reason_{lab}")})
                print(task, seed, p, {c: getattr(j, f"score_{l}") for l, c in zip("ABC", order)}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"{a.out}.csv", index=False)
    per = df.groupby(["task", "cond", "seed"]).score.mean().reset_index()
    tab = per.pivot_table(index=["task", "cond"], columns="seed", values="score")
    tab["mean"] = tab.mean(axis=1)
    (ROOT / f"{a.out}.md").write_text("mean judge score (1-5) over passes, per seed\n\n" + tab.round(2).to_string() + "\n")
    print(tab.round(2).to_string())


if __name__ == "__main__":
    main()
