"""Original | E1 | E2 | E3 strip for one task of one run, plus a text summary of the final checks.
  .venv/bin/python scripts/strip_fig.py probe28 probe28_flights_sparse_outliers [seed]"""
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from baselines.common import _execute, load_task

ROOT = Path(__file__).resolve().parents[1]


def main(run, task, seed="0"):
    t = load_task(ROOT / "tasks" / "dev" / task)
    png, _ = _execute(t.spec, t.df)
    ims = [Image.open(io.BytesIO(png)).convert("RGB")] + [
        Image.open(ROOT / f"runs.nosync/{run}/{c}/{task}/seed{seed}/chart.png").convert("RGB") for c in ("E1", "E2", "E3")]
    ims = [i.resize((int(i.width * 480 / i.height), 480)) if i.height > 480 else i for i in ims]
    o = Image.new("RGB", (sum(i.width for i in ims) + 60, max(i.height for i in ims) + 18), "white")
    dr, x = ImageDraw.Draw(o), 0
    for k, i in enumerate(ims):
        o.paste(i, (x, 18))
        dr.text((x + 4, 2), ["original", "E1", "E2", "E3"][k] + ("  " + t.meta["request"][:90] if k == 0 else ""), fill="black")
        x += i.width + 20
    o.save(ROOT / f"outputs/{task}.png")
    for c in ("E1", "E2", "E3"):
        r = json.load(open(ROOT / f"runs.nosync/{run}/{c}/{task}/seed{seed}/report.json"))
        ch = r.get("checks") or (r["rounds"][-1]["checks"] if r.get("rounds") else [])
        it = r.get("intent") or {}
        print(c, "rounds", max(len(r.get("rounds") or []) - 1, 0), [(k["goal"][:14], k["status"][0]) for k in ch])
        if it:
            print("    target", it.get("target"), "| goals", [(g["primitive"], g["subject"][:50]) for g in it["goals"]], "| n_target_rows", r.get("n_target_rows"))
        print("    ", (r.get("rounds") or [{}])[-1].get("changes", "")[:200])


if __name__ == "__main__":
    main(*sys.argv[1:])
