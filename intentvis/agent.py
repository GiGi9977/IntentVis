"""Reusable chart-editing agent, configured by an agent file (agents/*.yaml).

  agents/e1.yaml  request (+ spec, chart image, data context) -> LLM writes spec.   No goals, no iteration.
  agents/e2.yaml  intent inference (Localize, Categorize, GOALS) -> LLM writes spec with the intent;
                  render, measure every goal (+ preservation), feed failures back (<= goal_rounds).
  agents/e3.yaml  E2 + design guideline cards retrieved for the inferred intent.

The LLM always writes the spec. Same model, base inputs and compile-error retries across agents;
E2 and E3 share an identical intent step, so E3 - E2 isolates retrieval.
Entry points: run_agent(task, client, agent)  |  scripts/run_agent.py (any spec + data + request).
"""
from __future__ import annotations

import json
from typing import Literal

import pandas as pd
import yaml
from pathlib import Path

from pydantic import BaseModel, Field

from baselines.common import PROMPTS, Attempt, BaselineResult, SpecEdit, Task, _execute, _parse_spec
from intentvis import pipeline as P
from intentvis.llm.client import Image, LLMClient, UserTurn
from intentvis.operators.registry import METHODS, PROBLEMS, TASKS
from intentvis.render.spec_io import strip_data
from intentvis.retrieval.index import load_cards, query_from_context, retrieve
from intentvis.verify.goal_checks import PRIMITIVES, check_goals

ROOT = Path(__file__).resolve().parents[1]


def load_agent(path: str | Path) -> dict:
    a = yaml.safe_load(Path(path).read_text())
    for k in ("name", "intent", "rag", "prompts"):
        assert k in a, f"agent file {path}: missing '{k}'"
    assert a["intent"] or not a["rag"], "retrieval needs the inferred intent (rag requires intent)"
    return a


def make_task(spec: dict, df: pd.DataFrame, request: str, dataset_meta: dict | None = None, task_id: str = "adhoc") -> Task:
    """Wrap an arbitrary chart (spec + rows + request) as a Task. Rows need a unique `id` column."""
    df = df.copy()
    if "id" not in df.columns:
        df.insert(0, "id", [f"r{i}" for i in range(len(df))])
    df["id"] = df["id"].astype(str)
    return Task(task_id, {"id": task_id, "request": request, "scope": "whole_chart"}, spec, df, dataset_meta or {"fields": {}})


class ProblemItem(BaseModel):
    name: Literal[PROBLEMS]
    evidence: str


class GoalItem(BaseModel):
    primitive: Literal[PRIMITIVES]
    subject: str = Field(description="What the primitive applies to, in words.")


class Clause(BaseModel):
    text: str = Field(description="A part of the request, quoted.")
    role: Literal["core_need", "method", "purpose", "context", "constraint"]


class IntentOut(BaseModel):
    # field order = reasoning order: analyse the sentence, state the core need, then derive the rest
    reasoning: str
    clauses: list[Clause]
    core_need: str = Field(description="One sentence: what the user ultimately wants to see or do.")
    target: P.Target
    task: Literal[TASKS]
    problems: list[ProblemItem]
    explicit_method: Literal[METHODS + ("none",)]
    group_field: str | None
    goals: list[GoalItem]
    ambiguous: bool
    assumption: str
    question: str | None


class TargetOut(BaseModel):
    reasoning: str = Field(description="Which guideline (if any) bears on how the target is chosen, and what it implies.")
    target: P.Target


class PlanOut(BaseModel):
    reasoning: str
    target_rows: str = Field(description="The rows/marks the request refers to, in terms of the data context.")
    method: str = Field(description="The one method that will be used.")
    cards_used: list[str] = Field(description="Ids of the guideline cards that shaped the method; empty if none.")
    expected_result: str
    keep_unchanged: str


def _groups(df: pd.DataFrame, ctx: dict, group_field: str | None) -> pd.Series | None:
    if not group_field:
        return None
    if group_field in df.columns:
        d = df[df.kind == "node"] if ctx["chart_kind"] == "nodelink" else df
        return d.set_index(d["id"].astype(str))[group_field]
    return None


def _cards_text(r) -> str:
    rec = [{"id": h.card["id"], "title": h.card["title"], "guideline": h.card["guideline"],
            "how_we_apply_it": h.card.get("operationalization", ""), "source": h.card["sources"][0]["ref"].split(",")[0]}
           for h in r.recommendations]
    con = [{"id": h.card["id"], "guideline": h.card["guideline"],
            "forbids": h.card.get("forbids", []) + h.card.get("forbid_text", [])} for h in r.constraints]
    return yaml.safe_dump({"guideline_cards": rec, "constraint_cards": con}, sort_keys=False, allow_unicode=True, width=120)


def run_agent(task: Task, client: LLMClient, agent: dict, sample_index: int = 0) -> BaselineResult:
    intent, rag = bool(agent["intent"]), bool(agent["rag"])
    exec_retries, goal_rounds = int(agent.get("exec_retries", 2)), int(agent.get("goal_rounds", 0))
    prompts = agent["prompts"]
    name = agent["name"]
    res = BaselineResult(name, task.spec, None, False)
    df, spec = task.df, task.spec
    ctx = P.build_context(task)
    before_png, _ = _execute(spec, df)
    base = P.context_text(task, ctx)
    report: dict = {"agent": name, "agent_config": agent}

    def call(node, instr, turns, schema):
        out, rec = client.parse(f"{name}:{node}", instr, turns, schema, sample_index=sample_index)
        res.calls.append(rec)
        return out

    def edit(turns, stage):
        for k in range(exec_retries + 1):
            out = call(stage, instructions, turns, SpecEdit)
            s, err = _parse_spec(out.spec_json)
            png = None
            if s is not None:
                png, err = _execute(s, df)
            res.attempts.append(Attempt(f"{stage}#{k}", s, err, out.model_dump()))
            if err is None:
                return s, png, out, turns
            turns = turns + [UserTurn([f"Your spec failed to compile/render:\n{err}\nReturn a corrected COMPLETE spec."])]
        return None, None, None, turns

    goals, mask, groups, inferred_task, method = [], pd.Series(False, index=df.index), None, None, None
    if not intent:
        instructions = (PROMPTS / prompts["edit"]).read_text()
        turns = [UserTurn([base, "CURRENT CHART:", Image(before_png)])]
    else:
        und = call("understand", (PROMPTS / prompts["understand"]).read_text(),
                   [UserTurn([base, "CURRENT CHART:", Image(before_png)])], IntentOut)
        report["intent"] = und.model_dump()
        goals = [g.model_dump() for g in und.goals]
        inferred_task, method = und.task, (None if und.explicit_method == "none" else und.explicit_method)
        mask, groups = P.ground(und.target, df), _groups(df, ctx, und.group_field)
        report["n_target_rows"] = int(mask.sum())
        def intent_part():
            return "INFERRED INTENT:\n" + json.dumps({k: report["intent"][k] for k in (
                "core_need", "target", "task", "problems", "explicit_method", "group_field", "goals", "assumption")}, indent=1)

        parts = [base, intent_part()]
        if rag:
            r = retrieve(query_from_context(ctx, task=und.task, problems=[p.name for p in und.problems],
                                            explicit_method=method, text=task.meta["request"]),
                         load_cards(ROOT / agent["retrieval"]["cards"]), k=int(agent["retrieval"].get("k", 6)))
            report["retrieved"] = r.summary()
            cards = _cards_text(r)
            if "refine" in prompts and und.target.kind != "none":
                # the guidelines may bear on WHICH items are selected (how many, how extreme): reconsider the target with them
                rturns = [UserTurn([
                    base, intent_part(), f"Your target currently selects {int(mask.sum())} of {len(df)} rows "
                    f"({mask.mean():.1%}).", "RETRIEVED DESIGN GUIDELINES:\n" + cards, "CURRENT CHART:", Image(before_png)])]
                report["target_before_guidelines"] = und.target.model_dump()
                for k in range(exec_retries + 1):
                    ref = call("refine_target", (PROMPTS / prompts["refine"]).read_text(), rturns, TargetOut)
                    try:
                        new_mask = P.ground(ref.target, df)
                        break
                    except Exception as e:  # the refined predicate cannot be evaluated (e.g. text where a number is required)
                        report.setdefault("refine_errors", []).append(str(e)[:200])
                        rturns = rturns + [UserTurn([f"Your target could not be evaluated:\n{e}\nReturn a corrected target; "
                                                     "values and k must be numbers or category values from the data context."])]
                else:
                    ref, new_mask = None, mask  # keep the unrefined target if every retry failed
                if ref is not None:
                    report["target_refine_reasoning"] = ref.reasoning
                    und.target = ref.target
                    report["intent"]["target"] = und.target.model_dump()
                    mask = new_mask
                    report["n_target_rows"] = int(mask.sum())
                parts = [base, intent_part()]
            parts.append("RETRIEVED DESIGN GUIDELINES:\n" + cards)
        if "plan" in prompts:
            # design plan from intent + data context (+ cards in E3); the editor follows it
            pl = call("plan", (PROMPTS / prompts["plan"]).read_text(),
                      [UserTurn(parts + ["CURRENT CHART:", Image(before_png)])], PlanOut)
            report["plan"] = pl.model_dump()
            parts.append("DESIGN PLAN (follow it):\n" + json.dumps(report["plan"], indent=1))
        instructions = (PROMPTS / prompts["edit"]).read_text()
        turns = [UserTurn(parts + ["CURRENT CHART:", Image(before_png)])]

    new, png, out, turns = edit(turns, "edit")
    if new is None:
        report["checks"] = []
        res.report = report
        return res
    rounds = []
    for rnd in range(goal_rounds + 1):
        checks = check_goals(goals, spec, new, df, ctx, mask, groups, task=inferred_task, explicit_method=method)
        rounds.append({"round": rnd, "checks": checks, "changes": out.changes_summary})
        failed = [c for c in checks if c["status"] == "FAIL"]
        if not intent or not failed or rnd == goal_rounds:
            break  # an agent without intent inference has no goals and is never iterated
        msg = "MEASURED ON THE RENDERED CHART — these goals are not met yet:\n" + "\n".join(
            f"- {c['goal']}: {c['detail']}" + (f" (value {c['value']})" if c.get("value") is not None else "") for c in failed)
        msg += "\nRevise the edit so that all goals are met; return the COMPLETE spec."
        cand, cpng, cout, turns2 = edit(turns + [UserTurn(["YOUR EDITED SPEC:\n" + json.dumps(strip_data(new), indent=1),
                                                           "EDITED CHART:", Image(png), msg])], f"revise{rnd}")
        if cand is None:
            break
        new, png, out, turns = cand, cpng, cout, turns2
        res.visual_rounds_used = rnd + 1
    report["rounds"] = rounds
    report["checks"] = rounds[-1]["checks"]
    res.final_spec, res.final_png, res.ok = strip_data(new), png, True
    res.report = report
    return res
