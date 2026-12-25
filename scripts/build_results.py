"""Turn the per-model score files into one summary (JSON for the site, Markdown for people).

  python scripts/build_results.py --release modern [--scores DIR --calibration models/detector/calibration.json]

Reads results/v3/eval/*.json. With --scores (per-clip CSVs, not in git) it also
reports how often the three-way verdict is right, wrong or "uncertain".
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from detector.calibrate import verdict  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "v3")
CNN = {f"cnn_{m}": f"dvd_{m}_seed*" for m in ("none", "noise", "opus", "resample", "full")}


def load():
    runs = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{ROOT}/eval/*.json")}
    groups = {k: sorted(n for n in runs if n.startswith(v[:-1])) for k, v in CNN.items()}
    groups.update({n: [n] for n in runs if not n.startswith("dvd_")})
    return runs, {k: v for k, v in groups.items() if v}


def table(runs, groups):
    out = {}
    for g, names in groups.items():
        keys = runs[names[0]]["test"]
        out[g] = {"seeds": len(names), "select_eer": float(np.mean([v["eer"] for n in names for v in runs[n]["select"].values()])),
                  "test": {}}
        for k in keys:
            rows = [runs[n]["test"][k] for n in names]
            e = [r["eer"] for r in rows]
            cell = {"eer": float(np.mean(e)), "real_called_fake": float(np.mean([r["real_called_fake"] for r in rows])),
                    "fake_called_real": float(np.mean([r["fake_called_real"] for r in rows])),
                    "n_real": rows[0]["n_real"], "n_spoof": rows[0]["n_spoof"]}
            if len(e) > 1:
                cell["eer_sd"] = float(np.std(e, ddof=1))
            elif "eer_ci95" in rows[0]:
                cell["eer_ci95"] = rows[0]["eer_ci95"]
            out[g]["test"][k] = cell
    return out


def verdicts(scores_dir, name, cal):
    cells = {}
    for p in glob.glob(f"{scores_dir}/{name}__test_*.csv"):
        for r in csv.DictReader(open(p)):
            c = cells.setdefault(f"{r['corpus']}|{r['condition']}", {"real": [], "fake": []})
            c["real" if r["label"] == "1" else "fake"].append(verdict(float(r["score"]), cal))
    return {k: {f"{truth}_called_{v}": float(np.mean([x == v for x in got])) for truth, got in c.items()
                for v in ("real", "uncertain", "fake")} for k, c in sorted(cells.items())}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--release", required=True)
    p.add_argument("--scores")
    p.add_argument("--calibration")
    a = p.parse_args()
    runs, groups = load()
    s = {"released_model": a.release, "models": table(runs, groups)}
    if a.scores and a.calibration:
        s["release_verdicts"] = verdicts(a.scores, a.release, json.load(open(a.calibration)))
    json.dump(s, open(f"{ROOT}/summary.json", "w"), indent=1)

    cols = [c for c in ["cnn_v1", *CNN, "only19", "noaug", "main", "plus", "control", "modern"] if c in groups]
    lines = ["EER in % (lower is better, 50 = guessing). CNN columns except v1 are means over 3 seeds. "
             "`modern` is the released model; the README says what the others are.", "",
             "| Test set | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for k in s["models"][cols[0]]["test"]:
        lines.append(f"| {k.replace('|', ', ')} | " + " | ".join(f"{s['models'][c]['test'][k]['eer'] * 100:.1f}" for c in cols) + " |")
    open(f"{ROOT}/table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
