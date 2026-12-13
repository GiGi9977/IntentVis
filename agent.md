# agent.md — IntentVis

Guide for coding agents working on this repository. Read it fully before editing code.
IntentVis is a CS592 course project: **intent-aware modification of existing data visualizations with LLM agents**.
This file describes the system as it is now (conditions E1–E3). Earlier designs (an operator engine with a solver,
baselines A/B/B′, conditions D/O/S/G) were removed; their results remain in `runs.nosync/` and `outputs/`.

---

## 1. What we are building

Input: a **Vega-Lite spec** of an existing chart, its **data rows**, and a **one-sentence, possibly vague request**
("the clusters are laid out badly", "use a colour gradient to show density so I can see the trend").
Output: a modified spec, the rendered chart, and a report (inferred intent, goals, retrieved guidelines, measured checks).

The research question is two-fold, so the main comparison has three conditions that differ in exactly one thing each:

| condition | agent file | what the LLM gets / does |
|---|---|---|
| **E1** | `agents/e1.yaml` | request + spec + chart image + data context → LLM writes the edited spec. No goals, no iteration. |
| **E2** | `agents/e2.yaml` | E1 + **intent inference** (Localize, Categorize, Goals); after rendering, the goals are measured and failures are fed back (≤ 2 rounds). |
| **E3** | `agents/e3.yaml` | E2 + **design-guideline cards retrieved** for the inferred intent, given to the editing LLM. |

E1 → E2 isolates intent inference; E2 → E3 isolates retrieval (E2 and E3 share an identical intent step).
**The LLM writes the spec in all three.** The deterministic code supplies facts, resolves referents, retrieves cards and
*measures* results; it does not perform the edit.

---

## 2. Principles

1. **Raw data is authoritative.** The LLM sees a spec with the placeholder `"data": {"name": "table"}`; the system attaches the
   rows. The LLM may still derive fields (e.g. jitter via `calculate`), which the `values_preserved` check catches.
2. **Goals describe results, not methods.** A goal states what must be true of the finished chart; any method that achieves it
   passes. A method the user names and the purpose they give for it are not extra goals: the purpose says what the method must
   achieve. Do not add elements the user did not ask for and the goals do not need.
3. **Verification is measured on the rendered chart**, never an LLM self-judgement. A goal that cannot be measured is
   `UNVERIFIED` (reported, never counted as passed, never triggers a revision).
4. **Verifier ≠ evaluator.** Pipeline-side checks live in `intentvis/verify/`; scoring lives in `evaluation/` and the report
   scripts. Neither may call the other for metrics.
5. **Determinism.** Dated model snapshots only (`configs/models.yaml`); every LLM call is cached on disk keyed by
   (model, prompt, image hashes, schema, sample index). All conditions share model, inputs and retry budget.
6. **Keep changes minimal.** Fix exactly what was raised; do not add mechanisms, conditions or features on the side.

---

## 3. LLM backend: OpenAI GPT

- All model access goes through `intentvis/llm/client.py`; no other module imports `openai`.
- Responses API with structured outputs (`client.responses.parse(..., text_format=<pydantic model>)`); every LLM node returns a
  validated pydantic object. The client passes no tools, so the LLM cannot call functions.
- Profiles in `configs/models.yaml`: `smoke` (cheap, development) and `main` (reported experiments). Choose with `--profile`
  or the agent file's `model_profile`.
- Cache key = (model snapshot, prompt hash, image hashes, schema name, sample index); cache dir `.cache.nosync/llm`.
- API key from `OPENAI_API_KEY` (environment or `.env`); never hard-code or log it.

---

## 4. Vocabulary and guideline cards

`intentvis/operators/registry.py` holds the controlled vocabulary used by the intent step, the cards and retrieval:
**tasks** (locate, distribution, trend, compare, group, anomaly), **problems** (occlusion, low_salience, hidden_pattern,
hidden_structure, scale, encoding_mismatch, data_quality, style), **methods** a user may name, and a **registry of edit
operations** (names with a tier: always / budgeted / authorized) that cards recommend or forbid. Operations are names, not code.

`intentvis/retrieval/cards/*.yaml` — **35 general design-guideline cards** (23 recommendations, 12 constraints) built from
published sources (Draco rules, VizLinter, vislint_mpl, and perception / clutter / colour / network papers). Each card has
applicability conditions (chart kind, problem, task, data properties), recommended or forbidden operations, a `guideline`, and
`sources` where every source carries an `evidence` tag (`full_text`, `abstract`, `rule_file`, `slides`, `secondary`, `forum`,
`bibliography_only`, `unverified`). `scripts/card_index.py` regenerates `notes/card_sources.md`. Thresholds in cards are
provisional and ours.

`intentvis/retrieval/index.py`: deterministic retrieval. Query = inferred task, problems, explicit method, request text, plus
data properties from the data context (used only as applicability filters). Scores: problem match, task match, method match
(a method the user named ranks first), TF-IDF similarity as tie-breaker. Constraint cards forbid operations; a recommendation
whose operations are all forbidden is dropped. Modes `match` / `all` / `none` exist for ablations.

---

## 5. Repository layout

```
agents/            e1.yaml e2.yaml e3.yaml + README.md      agent definitions (steps, prompts, rounds, retrieval)
configs/           conditions.yaml (E1–E3 → agent files), models.yaml
intentvis/
  agent.py         run_agent(): the E1/E2/E3 flow, driven by an agent file;  make_task() wraps any chart
  pipeline.py      deterministic helpers: data context, grounding of the target predicate, fidelity check
  llm/             client.py (OpenAI wrapper + cache), prompts/{oneshot_edit,intent_understand,intent_edit}.md
  operators/       registry.py (vocabulary)
  retrieval/       index.py, cards/*.yaml
  render/          spec_io.py (attach data, render, 90 s render time limit), vegalite.py (scene model for raster)
  solver/          raster.py (numpy rasterisation, clutter metrics, CIELAB helpers)
  verify/          goal_checks.py (goals + preservation constraints, measured on the rendered chart)
  data/            synthetic.py (test fixtures)
baselines/common.py   Task, load_task, SpecEdit schema, spec parsing / execution with a render time limit
evaluation/        run.py (condition × task × seed runner), metrics/{rendered,scene}.py (scatter scoring from row ids)
scripts/           run_agent.py (any spec + data + request), make_*_tasks.py, fetch_datasets.py, preview_datasets.py,
                   spec_diff_report.py, nodelink_report.py, grid_selected.py, card_index.py, retrieval_demo.py
tasks/dev/         probe01–probe17: each = task.yaml (request, dataset, …) + spec.vl.json
notes/             card_sources.md, related_work_chart_editing.md, probe1_findings.md, papers/
runs.nosync/ outputs/   results and figures (git-ignored, not synced)
tests/
```

---

## 6. The E1–E3 flow (`intentvis/agent.py`)

1. **Data context** (`pipeline.build_context`, no LLM): chart kind (scatter / line / bar / node-link), field roles and ranges,
   what positions encode (value vs layout), share of rows with identical (x, y), values piled up at a boundary (clipping),
   skew, node overlap. Given to every condition as text.
2. **E1**: one LLM call (`oneshot_edit.md`) returns a complete spec. Compile / render errors are fed back (≤ `exec_retries`).
3. **E2/E3 intent step** (`intent_understand.md`, structured output in this order): `clauses` (each part of the request labelled
   core need / method / purpose / context / constraint) → `core_need` → `target` (predicate over data fields) → `task` →
   `problems` → `explicit_method` → `group_field` → `goals` → `ambiguous` / `assumption` / `question`.
   Goals are derived from the core need only (smallest set). The engine resolves the target predicate on the data
   (`pipeline.ground`); a grouping field the intent names (`group_field`) is used to check group goals.
4. **E3 only**: cards retrieved with the inferred intent are passed to the editor.
5. **Plan** (`plan.md`, E2 and E3): from the intent, data context (and the cards in E3) the LLM writes a short design plan
   (target rows, method, cards used, expected result, what stays unchanged); the editor follows it. Stored in `report.json` as `plan`.
6. **Edit** (`intent_edit.md`): use the user's named method if any, otherwise choose one (from the cards in E3); make the
   smallest change that meets the goals.
7. **Render and measure** (`verify/goal_checks.py`); failed goals are fed back with their measurements (≤ `goal_rounds`).
   Rendering runs in a child process with a 90 s limit; a timeout is reported to the editor like a render error.
8. Outputs: `spec.vl.json`, `chart.png`, `report.json` (intent, retrieved cards, per-round checks, LLM calls and tokens).

Run on any chart:

```bash
.venv/bin/python scripts/run_agent.py --agent agents/e2.yaml --spec chart.vl.json --data data.csv \
    --request "Make the clusters easier to tell apart" --out outputs/my_run
```

Run the experiment grid (resumable; output in `runs.nosync/<name>/<condition>/<task>/seed<k>/`):

```bash
.venv/bin/python -m evaluation.run --conditions E1 E2 E3 --tasks 'tasks/dev/probe16_*' --seeds 0 --profile smoke --name probe1
```

---

## 7. Goals and checks (`intentvis/verify/goal_checks.py`)

Goals (from intent inference) are measured on the rendered chart, **per chart kind**; any method that achieves the result passes.
A goal the kind has no measure for is `UNVERIFIED`, never judged by a measure meant for another kind.

| chart kind | distinguishable | readable |
|---|---|---|
| scatter | target vs rest: colour ΔE ≥ 10; groups: distinct colours **or** separation by position (silhouette ≥ 0.5); otherwise levels of overlap density: effective lightness levels ≥ 5 | trend: `UNVERIFIED`; otherwise low saturation, or density levels distinguishable |
| node-link | target vs rest; groups: colour **or** position, **and** node overlap ≤ 0.08; with no target or group: node overlap only (`FAIL` if high, else `UNVERIFIED`) | node overlap ≤ 0.08 |
| line | target vs rest; groups (series colours) | trend: vertical extent used by the lines ≥ 0.5 |
| bar | target vs rest; groups | none |
| every kind | **disclosed**: annotation marks (rule / text) present for a clipped or missing-data artefact | |

Constraints checked for every condition (`PASS` / `FAIL`; `UNVERIFIED` when the user asked to aggregate). Each constraint applies according
to what the ORIGINAL chart draws (measured on its render), not to a chart-kind label, so a new chart type gets exactly the checks whose
precondition it meets:

| constraint | applies when the original draws | what it requires |
|---|---|---|
| `values_preserved` | always | position fields not replaced by derived/jittered ones |
| `panels_kept` | always | no new charts: the edit may not add side-by-side/stacked/faceted panels (layers for labels and overlays are fine); exempt when the user asked for facets |
| `context_visible` | a target exists | the non-target marks stay visible |
| `rows_preserved` | row-level symbols (scatter points, network nodes) | every row still drawn as its own mark |
| `edges_preserved`, `edges_attached` | marks connecting two rows (edge `rule`s) | all edges drawn; both ends sit on their own two nodes |
| `node_size_kept` | connected symbols | median area >= 50% of the original (overlap must be removed by moving, not by shrinking) |
| `lines_preserved` | line marks | no line vertices lost |
| `bars_preserved`, `bar_axis_zero` | `bar` marks | no bar positions lost (stacking into one position counts as lost); quantitative axis starts at zero, not logarithmic |

A chart that draws none of these (e.g. a heatmap of aggregated cells) only gets `values_preserved`. The goal measures further down are
still organised by chart kind.

Statuses: only `FAIL` triggers a revision. Edges are recognised as `rule` marks carrying the edge row id, and the table needs `src` / `dst`
fields; edges drawn another way count as not drawn. Design constraints such as "no rainbow colour map for ordered values" are not checked
here; they reach E3 only through retrieved cards. All thresholds are provisional.

---

## 8. Tasks, data, environment

- A **task** is a spec + data + request (`tasks/dev/<id>/{task.yaml,spec.vl.json}`); `scripts/make_probe_tasks.py`,
  `make_nodelink_tasks.py`, `make_density_task.py` generate them. All 17 tasks were written by the AI assistant
  (`author: assistant`). `task.yaml` still carries `eval`, `annotated_intent`, `is_conflict`, `special_entities`, which the
  report scripts and the legacy scatter scoring read; they are not inputs to the agents.
- Datasets: `scripts/fetch_datasets.py` downloads public data to `datasets.nosync/raw/` and writes
  `datasets.nosync/processed/<name>/{data.parquet,meta.yaml}` (field roles, units, notes). Used by the tasks: flights_200k,
  california_housing, diamonds, gaia_hr, gapminder, openflights_airports, owid_co2, stocks, unemployment_industries,
  seattle_weather; `airport_network` / `airport_network_kk` (120 top airports, 2 342 route edges, node + edge rows in one table)
  are built by `make_nodelink_tasks.py`.
- Environment: the repo lives in iCloud Drive, so the venv is `.venv.nosync` with a `.venv` symlink (never create a venv or
  caches under a synced name):

```bash
python3.12 -m venv .venv.nosync && ln -s .venv.nosync .venv
.venv/bin/pip install -e ".[dev,llm]"
```

Report scripts: `spec_diff_report.py <run>` (spec-level flags for any chart type), `nodelink_report.py <run>` (overlap, edge
attachment, cluster separation w.r.t. the stored `region` field), `grid_selected.py <run> <task…>` (original | E1 | E2 | E3).

---

## 9. Known limits and open items

- **Evaluation is not rewritten yet.** `evaluation/run.py` still scores with the legacy scatter metrics; node-link and line/bar
  charts are judged with the report scripts and by eye.
- **Goal-check gaps left:** the colour criterion for group goals does not check that the colours match the groups; trend
  readability on a scatter is `UNVERIFIED`; the node-overlap threshold (0.08) is strict and untuned.
- **Ambiguity:** the intent step often reports `ambiguous = false` even when a request has two reasonable readings
  (e.g. what 'clusters' means); there is no reference answer for such requests.
- **Vega-Lite has no layout algorithms**: a node-link re-layout can only use coordinates the editor derives with `calculate`.
- The data-context censoring detector can flag natural boundaries (e.g. precipitation = 0) as clipping.
- The `operationalization` text of some cards was written for the removed operator engine (it mentions a solver) and is shown
  to the editor in E3; review before reporting E3 results.
- Results so far are single-seed runs on the `smoke` model; thresholds are provisional; tasks are AI-authored.

---

## 10. Working rules

- Run `.venv/bin/python -m pytest -q` before reporting a change as done.
- No LLM calls inside `verify/` or `evaluation/`.
- Prompts live in `intentvis/llm/prompts/*.md`, not inline.
- Keep secrets (API keys) in `.env`; never commit it.
- Keep changes minimal and in scope; do not add conditions, goals or checks that were not asked for.
