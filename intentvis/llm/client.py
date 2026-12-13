"""The only module that talks to OpenAI (agent.md §3 "LLM backend").

* Responses API + structured outputs: every call returns a validated pydantic object.
* Disk cache keyed by (model, instructions, input with images hashed, schema, params,
  sample_index): identical requests are never paid for twice, and runs are replayable.
* Every call yields a CallRecord (tokens, cost if priced, latency, cache hit) for cost reports.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
T = TypeVar("T", bound=BaseModel)


def _load_env() -> None:
    env = ROOT / ".env"
    if env.exists() and "OPENAI_API_KEY" not in os.environ:
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class CallRecord:
    node: str
    model: str
    schema: str
    sample_index: int
    cache_hit: bool
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float | None = None
    latency_s: float = 0.0
    error: str | None = None


@dataclass
class Image:
    png: bytes

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.png).hexdigest()[:16]

    def data_url(self) -> str:
        return "data:image/png;base64," + base64.b64encode(self.png).decode()


@dataclass
class UserTurn:
    """One user message: text parts and images, in order."""

    parts: list[str | Image] = field(default_factory=list)


class LLMClient:
    def __init__(self, profile: str | None = None, config_path: Path = ROOT / "configs" / "models.yaml"):
        cfg = yaml.safe_load(config_path.read_text())
        self.profile_name = profile or cfg["default_profile"]
        prof = cfg["profiles"][self.profile_name]
        self.model: str = prof["model"]
        self.reasoning_effort: str | None = prof.get("reasoning_effort")
        self.prices = (cfg.get("prices_per_mtok") or {}).get(self.model)
        self.cache_dir = ROOT / cfg["cache_dir"]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = None

    # ------------------------------------------------------------ internals
    @property
    def client(self):
        if self._client is None:
            _load_env()
            from openai import OpenAI

            self._client = OpenAI()
        return self._client

    @staticmethod
    def _input(turns: list[UserTurn]) -> list[dict]:
        out = []
        for t in turns:
            content = []
            for p in t.parts:
                if isinstance(p, Image):
                    content.append({"type": "input_image", "image_url": p.data_url(), "detail": "high"})
                else:
                    content.append({"type": "input_text", "text": p})
            out.append({"role": "user", "content": content})
        return out

    def _key(self, instructions: str, turns: list[UserTurn], schema: type[BaseModel], sample_index: int) -> str:
        canon = {
            "model": self.model,
            "effort": self.reasoning_effort,
            "instructions": instructions,
            "turns": [[p if isinstance(p, str) else {"image": p.sha} for p in t.parts] for t in turns],
            "schema": schema.__name__,
            "schema_json": schema.model_json_schema(),
            "sample_index": sample_index,
        }
        return hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest()

    def _cost(self, rec: CallRecord) -> float | None:
        if not self.prices:
            return None
        p = self.prices
        uncached = rec.input_tokens - rec.cached_input_tokens
        return (uncached * p["input"] + rec.cached_input_tokens * p.get("cached_input", p["input"])
                + rec.output_tokens * p["output"]) / 1e6

    # ------------------------------------------------------------ public
    def parse(
        self,
        node: str,
        instructions: str,
        turns: list[UserTurn],
        schema: type[T],
        sample_index: int = 0,
    ) -> tuple[T, CallRecord]:
        key = self._key(instructions, turns, schema, sample_index)
        path = self.cache_dir / f"{key}.json"
        rec = CallRecord(node, self.model, schema.__name__, sample_index, cache_hit=path.exists())
        if path.exists():
            blob = json.loads(path.read_text())
        else:
            t0 = time.perf_counter()
            kwargs = {}
            if self.reasoning_effort:
                kwargs["reasoning"] = {"effort": self.reasoning_effort}
            resp = self.client.responses.parse(
                model=self.model, instructions=instructions, input=self._input(turns), text_format=schema, **kwargs
            )
            u = resp.usage
            blob = {
                "output_text": resp.output_text,
                "model": resp.model,
                "usage": {
                    "input_tokens": u.input_tokens,
                    "cached_input_tokens": getattr(u.input_tokens_details, "cached_tokens", 0) or 0,
                    "output_tokens": u.output_tokens,
                    "reasoning_tokens": getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0,
                },
                "latency_s": time.perf_counter() - t0,
            }
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(blob))
            tmp.rename(path)
        for k, v in blob["usage"].items():
            setattr(rec, k, v)
        rec.latency_s = 0.0 if rec.cache_hit else blob["latency_s"]
        rec.cost_usd = self._cost(rec)
        return schema.model_validate_json(blob["output_text"]), rec


def records_to_dicts(recs: list[CallRecord]) -> list[dict]:
    return [asdict(r) for r in recs]
