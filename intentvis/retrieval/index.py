"""Design-guideline retrieval (the RAG step of Solution).

Query  = Categorize output (task, problems, explicit method) + chart kind + data properties
         from the DataContext (for the cards' applicability filters) + the request text.
Result = recommendation cards ranked by relevance, the constraint cards that apply, and the
         operator shortlist they imply (forbidden operators removed, ordered by tier then score).

Matching (deterministic):
  hard filters   card.applies_when.chart must contain the chart kind; every applies_when.data
                 condition must hold on the measured data.
  soft score     +3 problem overlap, +2 task match, +3 explicit-method match (the user's own words
                 outrank inferred intent), + TF-IDF cosine(request, card text) as a tie-breaker.
  relevance      a recommendation needs a problem, task or method match; a constraint applies when
                 its filters pass and it lists no problem/task, or one of them matches.
Modes: "match" (default), "all" (every card; ablation), "none" (no cards; ablation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from intentvis.operators.registry import CHARTS, METHODS, PROBLEMS, REGISTRY, TASKS

CARDS_DIR = Path(__file__).resolve().parent / "cards"
TIER_ORDER = {"always": 0, "budgeted": 1, "authorized": 2}
GEO_FIELDS = {"lat", "lon", "latitude", "longitude", "lng"}
# how a card's source finding was checked (see notes/card_sources.md)
EVIDENCE = ("full_text", "abstract", "rule_file", "slides", "secondary", "forum", "bibliography_only", "unverified")


# ---------------------------------------------------------------- cards
def load_cards(cards_dir: Path = CARDS_DIR) -> list[dict]:
    cards = [yaml.safe_load(p.read_text()) for p in sorted(cards_dir.glob("*.yaml"))]
    for c in cards:
        validate_card(c)
    return cards


def validate_card(c: dict) -> None:
    cid = c.get("id", "?")
    assert c.get("kind") in ("recommend", "constraint"), f"{cid}: kind"
    assert c.get("strength") in ("hard", "soft"), f"{cid}: strength"
    assert c.get("sources"), f"{cid}: every card needs at least one source"
    for s in c["sources"]:
        assert s.get("ref") and s.get("locator"), f"{cid}: source needs ref and locator"
        assert s.get("evidence") in EVIDENCE, f"{cid}: evidence must be one of {EVIDENCE}"
    assert c.get("guideline"), f"{cid}: guideline text"
    aw = c.get("applies_when", {})
    for key, allowed in (("chart", CHARTS), ("problem", PROBLEMS), ("task", TASKS)):
        bad = set(aw.get(key, [])) - set(allowed)
        assert not bad, f"{cid}: unknown {key} {bad}"
    assert not set(c.get("methods", [])) - set(METHODS), f"{cid}: unknown method"
    for op in c.get("operators", []) + c.get("forbids", []):
        assert op in REGISTRY, f"{cid}: operator '{op}' not in registry"
    if c["kind"] == "recommend":
        assert c.get("operators"), f"{cid}: recommendation without operators"
        if c["strength"] == "hard":
            assert c.get("check"), f"{cid}: a hard recommendation needs a check (agent.md §4)"
    else:
        assert c.get("forbids") or c.get("forbid_text"), f"{cid}: constraint forbids nothing"


# ---------------------------------------------------------------- query
@dataclass
class Query:
    chart: str
    task: str | None = None
    problems: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)  # position_encodes, censored, skewed, exact_overlap, n_rows, geographic
    explicit_method: str | None = None
    text: str = ""


def _n_unique(ctx: dict, fld: str | None) -> int:
    f = ctx.get("fields", {}).get(fld or "", {})
    return int(f.get("n_unique", len(f.get("values", [])) if "values" in f else 0))


def data_properties(ctx: dict) -> dict:
    """Measured data properties from a pipeline DataContext (intentvis.pipeline.build_context)."""
    plotted = ctx.get("plotted", {})
    enc = ctx.get("encodings", {})
    series_field = (enc.get("detail") or enc.get("color") or {}).get("field")
    color = enc.get("color", {})
    x = enc.get("x", {})
    return {
        "has_nonpositive": any(p.get("position_encodes") == "value" and p.get("field") in ctx.get("fields", {}) and
                               (ctx["fields"][p["field"]].get("range") or [1])[0] <= 0 for p in plotted.values()),
        "temporal_x": x.get("type") == "temporal" or bool(x.get("timeUnit")),
        "x_nominal": x.get("type") == "nominal",
        "n_series": _n_unique(ctx, series_field) if ctx.get("chart_kind") == "line" else 0,
        "color_categories": _n_unique(ctx, color.get("field")) if color.get("type") in ("nominal", "ordinal") else 0,
        "position_encodes": ctx.get("position_semantics", "value"),
        "censored": any("censored" in p for p in plotted.values()),
        "skewed": any(p.get("skewed") for p in plotted.values()),
        "exact_overlap": ctx.get("exact_overlap_share", 0.0),
        "n_rows": ctx.get("n_rows", 0),
        "geographic": {p.get("field", "").lower() for p in plotted.values()} >= {"lat", "lon"}
                      or {p.get("field", "").lower() for p in plotted.values()} >= {"latitude", "longitude"},
    }


def query_from_context(ctx: dict, *, task: str | None, problems: list[str], explicit_method: str | None = None,
                       text: str = "") -> Query:
    """Query from the understood intent; the DataContext only supplies chart kind and data properties
    used by the cards' applicability filters (e.g. position semantics, negative values)."""
    return Query(ctx.get("chart_kind", "scatter"), task, list(problems), data_properties(ctx), explicit_method, text)


# ---------------------------------------------------------------- retrieval
@dataclass
class Hit:
    card: dict
    score: float
    reasons: list[str]


@dataclass
class RetrievalResult:
    recommendations: list[Hit]
    constraints: list[Hit]
    forbidden: set[str]
    operators: list[str]  # shortlist: allowed operators from the recommendations, by tier then score

    def summary(self) -> dict:
        return {
            "recommendations": [{"id": h.card["id"], "score": round(h.score, 2), "why": h.reasons,
                                 "operators": h.card.get("operators", []), "check": h.card.get("check"),
                                 "sources": [f"{s['ref'].split(',')[0]} [{s['evidence']}]" for s in h.card["sources"]]}
                                for h in self.recommendations],
            "constraints": [{"id": h.card["id"], "forbids": h.card.get("forbids", []) + h.card.get("forbid_text", [])}
                            for h in self.constraints],
            "operators": [{"name": o, "tier": REGISTRY[o].tier}
                          for o in self.operators],
        }


def _data_ok(cond: dict, data: dict) -> tuple[bool, list[str]]:
    why = []
    for k, v in (cond or {}).items():
        if k.endswith("_gt"):
            ok = (data.get(k[:-3]) or 0) > v
        elif k.endswith("_lt"):
            ok = (data.get(k[:-3]) or 0) < v
        else:
            ok = data.get(k, False if isinstance(v, bool) else None) == v
        if not ok:
            return False, []
        why.append(f"data:{k}")
    return True, why


class _TextSim:
    def __init__(self, cards: list[dict]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.ids = [c["id"] for c in cards]
        self.vec = TfidfVectorizer(stop_words="english")
        self.mat = self.vec.fit_transform([f"{c['title']} {c.get('guideline', '')}" for c in cards])

    def __call__(self, text: str) -> dict[str, float]:
        if not text.strip():
            return {i: 0.0 for i in self.ids}
        sims = (self.mat @ self.vec.transform([text]).T).toarray().ravel()
        return dict(zip(self.ids, sims))


def retrieve(q: Query, cards: list[dict] | None = None, *, k: int = 5, mode: str = "match",
             rel_cut: float = 0.6) -> RetrievalResult:
    cards = load_cards() if cards is None else cards
    if mode == "none":
        return RetrievalResult([], [], set(), [])
    sim = _TextSim(cards)(q.text)
    recs, cons = [], []
    for c in cards:
        aw = c.get("applies_when", {})
        if mode == "all":
            (recs if c["kind"] == "recommend" else cons).append(Hit(c, 0.0, ["mode:all"]))
            continue
        if aw.get("chart") and q.chart not in aw["chart"]:
            continue
        ok, why = _data_ok(aw.get("data"), q.data)
        if not ok:
            continue
        score = 0.0
        p_hit = set(aw.get("problem", [])) & set(q.problems)
        t_hit = q.task is not None and q.task in aw.get("task", [])
        m_hit = q.explicit_method is not None and q.explicit_method in c.get("methods", [])
        if p_hit:
            score += 3
            why.append(f"problem:{','.join(sorted(p_hit))}")
        if t_hit:
            score += 2
            why.append(f"task:{q.task}")
        if m_hit:
            score += 3
            why.append(f"method:{q.explicit_method}")
        score += sim.get(c["id"], 0.0)
        if c["kind"] == "recommend":
            if p_hit or t_hit or m_hit:
                recs.append(Hit(c, score, why))
        else:
            unconditional = not aw.get("problem") and not aw.get("task")
            if unconditional or p_hit or t_hit:
                cons.append(Hit(c, score, why))
    forbidden = {op for h in cons for op in h.card.get("forbids", [])}
    for h in recs:  # a hard recommendation's own forbids (e.g. show-data-quality) also apply
        if h.card["strength"] == "hard":
            forbidden |= set(h.card.get("forbids", []))
    if mode == "match":  # a recommendation whose every operator is forbidden here is not usable
        recs = [h for h in recs if set(h.card.get("operators", [])) - forbidden]
    recs.sort(key=lambda h: -h.score)
    recs = recs[:k] if mode == "match" else recs
    # operators come only from cards close to the best match; within those, cheapest tier first
    top = recs[0].score if recs else 0.0
    ranked: dict[str, float] = {}
    for h in (h for h in recs if mode == "all" or h.score >= rel_cut * top):
        for op in h.card.get("operators", []):
            if op not in forbidden and REGISTRY[op].charts and q.chart in REGISTRY[op].charts:
                ranked[op] = max(ranked.get(op, -1e9), h.score)
    ops = sorted(ranked, key=lambda o: (TIER_ORDER[REGISTRY[o].tier], -ranked[o]))
    return RetrievalResult(recs, cons, forbidden, ops)
