# Chart-editing agents

Each YAML file defines one reusable agent. The same files drive the experiments
(`configs/conditions.yaml` → E1/E2/E3) and ad-hoc use (`scripts/run_agent.py`).

| file | agent | what it does |
|---|---|---|
| `e1.yaml` | E1-direct | request → LLM writes the edited Vega-Lite spec (no intent, no goals, no retrieval, no iteration) |
| `e2.yaml` | E2-intent | infer target, task, problems and **goals** → LLM edits with that intent → render, measure goals, feed failures back (≤ `goal_rounds`) |
| `e3.yaml` | E3-intent-rag | E2 + design-guideline cards retrieved for the inferred intent |

## Fields

| field | meaning |
|---|---|
| `name`, `description` | identification |
| `model_profile` | model profile in `configs/models.yaml` (dated snapshot) |
| `intent` | run the intent step (Localize, Categorize, Goal) |
| `rag` | retrieve guideline cards for the inferred intent (requires `intent`) |
| `retrieval.cards`, `retrieval.k` | card library folder; number of recommendation cards given to the editor |
| `goal_rounds` | max revisions triggered by goals that fail when measured on the rendered chart |
| `exec_retries` | retries when the spec does not compile/render |
| `prompts.understand`, `prompts.plan` (optional), `prompts.edit` | prompt files in `intentvis/llm/prompts/`; `plan` adds a design-plan step before editing |

## Run on any chart

```bash
.venv/bin/python scripts/run_agent.py --agent agents/e2.yaml \
    --spec my_chart.vl.json --data my_data.csv \
    --request "Make the clusters easier to tell apart" --out outputs/my_run
```

Optional `--meta fields.yaml` (same format as `datasets.nosync/processed/*/meta.yaml`) adds field roles and
notes to the data context. Outputs: `spec.vl.json`, `chart.png`, `report.json` (intent, goals, retrieved
cards, measured checks per round, LLM calls).

To make a new variant (e.g. more revision rounds or another model), copy a file and change its fields;
add it to `configs/conditions.yaml` as `{impl: agent, file: agents/<new>.yaml}` to include it in experiments.
