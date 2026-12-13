"""Blind human-rating sheet: the PRIMARY evaluation (does the chart do what the user asked?).

  .venv/bin/python -m evaluation.rating_sheet probe17_main_size probe19_hl probe22 --out outputs/rating --seed 0

For each (task, seed) that has finished E1, E2 and E3 outputs it shows the request, the original chart, and the three
edited charts in a random order labelled A/B/C (the rater never sees the condition). Open <out>/index.html in a browser,
rate every chart, press "Download ratings.csv". The condition behind each label is only in <out>/key.json.
Ratings (per chart): intent 1-5 (does it do what the request asked, taking the request at face value),
visual 1-5 (readability / look), faithful (same data still shown, nothing dropped or invented), acceptable (yes/no).
"""
from __future__ import annotations

import argparse
import html
import json
import random
import shutil
from pathlib import Path

from baselines.common import _execute, load_task

ROOT = Path(__file__).resolve().parents[1]
CONDS = ("E1", "E2", "E3")


def find_items(runs: list[str], model: str) -> dict:
    items: dict = {}
    for run in runs:
        for chart in sorted((ROOT / "runs.nosync" / run).glob("E*/*/seed*/chart.png")):
            seed_dir = chart.parent
            cond, task, seed = seed_dir.parents[1].name, seed_dir.parent.name, int(seed_dir.name[4:])
            if cond not in CONDS or not (seed_dir / "log.json").exists():
                continue
            if model and model not in str(json.loads((seed_dir / "log.json").read_text()).get("model")):
                continue
            items.setdefault((task, seed), {})[cond] = chart
    return {k: v for k, v in items.items() if set(v) == set(CONDS)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="outputs/rating")
    ap.add_argument("--model", default="gpt-5.5")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random A/B/C order")
    a = ap.parse_args()
    out = ROOT / a.out
    shutil.rmtree(out, ignore_errors=True)
    (out / "img").mkdir(parents=True)
    items = find_items(a.runs, a.model)
    rng = random.Random(a.seed)
    order = list(items)
    rng.shuffle(order)                                   # item order is random too
    key, cards = {}, []
    for n, (task, seed) in enumerate(order, 1):
        iid = f"item{n:02d}"
        t = load_task(ROOT / "tasks" / "dev" / task)
        png, _ = _execute(t.spec, t.df)
        (out / "img" / f"{iid}_original.png").write_bytes(png)
        conds = list(CONDS)
        rng.shuffle(conds)
        key[iid] = {"task": task, "seed": seed, "labels": {"ABC"[i]: c for i, c in enumerate(conds)}}
        imgs = []
        for i, c in enumerate(conds):
            shutil.copy(items[(task, seed)][c], out / "img" / f"{iid}_{'ABC'[i]}.png")
            imgs.append(f"""<div class="opt"><h4>Chart {'ABC'[i]}</h4><img src="img/{iid}_{'ABC'[i]}.png">
<label>Does it do what the request asked? <select data-k="{iid}|{'ABC'[i]}|intent"><option value="">-</option>{''.join(f'<option>{v}</option>' for v in range(1, 6))}</select> (1 = not at all, 5 = fully)</label>
<label>Readability / look <select data-k="{iid}|{'ABC'[i]}|visual"><option value="">-</option>{''.join(f'<option>{v}</option>' for v in range(1, 6))}</select></label>
<label>Still shows the same data (nothing dropped or invented)? <select data-k="{iid}|{'ABC'[i]}|faithful"><option value="">-</option><option>yes</option><option>no</option><option>unsure</option></select></label>
<label>Would you accept it as the answer? <select data-k="{iid}|{'ABC'[i]}|acceptable"><option value="">-</option><option>yes</option><option>no</option></select></label></div>""")
        cards.append(f"""<section><h3>{iid}</h3><p class="req">Request: &ldquo;{html.escape(t.meta['request'])}&rdquo;</p>
<div class="orig"><h4>Original</h4><img src="img/{iid}_original.png"></div><div class="row">{''.join(imgs)}</div></section>""")
    (out / "key.json").write_text(json.dumps(key, indent=1))
    page = f"""<!doctype html><meta charset="utf-8"><title>Chart edit rating</title>
<style>body{{font:14px system-ui;max-width:1500px;margin:20px auto;padding:0 16px}}section{{border-top:2px solid #888;margin:24px 0;padding-top:8px}}
.req{{font-size:16px;font-weight:600}}.row{{display:flex;gap:14px;flex-wrap:wrap}}.opt{{flex:1 1 440px;min-width:380px}}.opt img,.orig img{{max-width:100%;border:1px solid #ccc}}
label{{display:block;margin:4px 0}}.orig{{max-width:520px;margin-bottom:12px}}button{{padding:8px 16px;font-size:15px}}</style>
<h2>Rate each edited chart (the three charts are in random order)</h2>
<p>Judge only what is on screen. Rate every chart in an item; use the request as written, do not guess what the author wanted.</p>
{''.join(cards)}<p><button onclick="dl()">Download ratings.csv</button> <label>Rater name: <input id="rater"></label></p>
<script>
const KEY='ratings_v1';let S=JSON.parse(localStorage.getItem(KEY)||'{{}}');
document.querySelectorAll('select').forEach(s=>{{if(S[s.dataset.k])s.value=S[s.dataset.k];s.onchange=()=>{{S[s.dataset.k]=s.value;localStorage.setItem(KEY,JSON.stringify(S))}}}});
function dl(){{const r={{}};document.querySelectorAll('select').forEach(s=>{{const[i,l,f]=s.dataset.k.split('|');const k=i+'|'+l;(r[k]=r[k]||{{item:i,label:l}})[f]=s.value}});
let c='rater,item,label,intent,visual,faithful,acceptable\\n';const who=document.getElementById('rater').value||'rater1';
Object.values(r).forEach(x=>c+=[who,x.item,x.label,x.intent,x.visual,x.faithful,x.acceptable].join(',')+'\\n');
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([c],{{type:'text/csv'}}));a.download='ratings_'+who+'.csv';a.click()}}
</script>"""
    (out / "index.html").write_text(page)
    print(f"{len(order)} items -> {out / 'index.html'} (key: {out / 'key.json'})")


if __name__ == "__main__":
    main()
