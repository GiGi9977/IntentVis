"""Shared pieces of the chart-editing agents (E1-E3): the Task wrapper, task loading, the LLM output schema for a
spec edit, attempt/result records, and spec parsing / execution with a render time limit."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, Field

from intentvis.llm.client import CallRecord
from intentvis.render.spec_io import attach_data, render_png_timed, validate


ROOT = Path(__file__).resolve().parents[1]


PROMPTS = ROOT / "intentvis" / "llm" / "prompts"


class SpecEdit(BaseModel):
    reasoning: str = Field(description="Brief reasoning about what the user wants and how to achieve it.")
    assumed_intent: str = Field(description="One sentence: the goal you assume behind the request.")
    changes_summary: str = Field(description="What you changed, in one or two sentences.")
    spec_json: str = Field(description='The COMPLETE modified Vega-Lite v5 spec as a JSON string, with "data": {"name": "table"}.')


@dataclass
class Task:
    id: str
    meta: dict
    spec: dict  # placeholder-data spec ("before")
    df: pd.DataFrame
    dataset_meta: dict

    @property
    def special_ids(self) -> list[str]:
        return list(map(str, self.meta.get("special_entities", {}).get("ids", [])))


ANNOTATION_COLUMNS = {"is_outlier", "is_capped", "wd_candidate"}


def load_task(task_dir: Path) -> Task:
    meta = yaml.safe_load((task_dir / "task.yaml").read_text())
    spec = json.loads((task_dir / "spec.vl.json").read_text())
    dproc = ROOT / "datasets.nosync" / "processed" / meta["dataset"]
    df = pd.read_parquet(dproc / "data.parquet")
    if meta.get("row_filter"):
        df = df.query(meta["row_filter"]).reset_index(drop=True)
    df = df.drop(columns=[c for c in ANNOTATION_COLUMNS if c in df.columns])
    return Task(meta["id"], meta, spec, df, yaml.safe_load((dproc / "meta.yaml").read_text()))


@dataclass
class Attempt:
    stage: str
    spec: dict | None
    error: str | None
    output: dict


@dataclass
class BaselineResult:
    condition: str
    final_spec: dict  # placeholder-data spec
    final_png: bytes | None
    ok: bool
    calls: list[CallRecord] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    visual_rounds_used: int = 0
    n_cards: int = 0


def _parse_spec(text: str) -> tuple[dict | None, str | None]:
    try:
        spec = json.loads(text)
    except json.JSONDecodeError as e:
        return None, f"spec_json is not valid JSON: {e}"
    if not isinstance(spec, dict):
        return None, "spec_json must be a JSON object"
    return spec, None


def _execute(spec: dict, df: pd.DataFrame) -> tuple[bytes | None, str | None]:
    full = attach_data(spec, df)
    err = validate(full)
    if err:
        return None, err
    return render_png_timed(full)  # a render that exceeds the time limit counts as an execution error
