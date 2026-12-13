"""Original | E1 | E2 | E3 strips for the follow-up tasks (probe24-27) and a text summary of their checks."""
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

from baselines.common import _execute, load_task

ROOT = Path(__file__).resolve().parents[1]


def main():
    for T in ["probe24_flights_outliers", "probe25_flights_relation", "probe26_network_hubs", "probe27_network_edges"]:
        t = load_task(ROOT / "tasks" / "dev" / T)
        png, _ = _execute(t.spec, t.df)
        ims = [Image.open(io.BytesIO(png)).convert("RGB")] + [
            Image.open(ROOT / f"runs.nosync/followup/{c}/{T}/seed0/chart.png").convert("RGB") for c in ("E1", "E2", "E3")]
        ims = [i.resize((int(i.width * 480 / i.height), 480)) if i.height > 480 else i for i in ims]
        w, h = sum(i.width for i in ims) + 60, max(i.height for i in ims)
        o = Image.new("RGB", (w, h + 18), "white")
        dr, x = ImageDraw.Draw(o), 0
        for k, i in enumerate(ims):
            o.paste(i, (x, 18))
            dr.text((x + 4, 2), ["original", "E1", "E2", "E3"][k] + ("  " + t.meta["request"][:80] if k == 0 else ""), fill="black")
            x += i.width + 20
        o.save(ROOT / f"outputs/{T}.png")
        print(T)
        for c in ("E1", "E2", "E3"):
            r = json.load(open(ROOT / f"runs.nosync/followup/{c}/{T}/seed0/report.json"))
            ch = r.get("checks") or (r["rounds"][-1]["checks"] if r.get("rounds") else [])
            print("  ", c, "rounds", max(len(r.get("rounds") or []) - 1, 0), [(k["goal"][:14], k["status"][0]) for k in ch],
                  "|", (r.get("rounds") or [{}])[-1].get("changes", "")[:140])
    for c in ("E2", "E3"):
        r = json.load(open(ROOT / f"runs.nosync/probe23_panel/{c}/probe23_gapminder_heatmap/seed0/report.json"))
        print("probe23_panel", c, "rounds", len(r["rounds"]) - 1, [(k["goal"][:10], k["status"][0]) for k in r["rounds"][-1]["checks"]],
              r["rounds"][-1]["changes"][:200])


if __name__ == "__main__":
    main()
