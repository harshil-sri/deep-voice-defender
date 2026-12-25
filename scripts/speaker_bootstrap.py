"""In-the-Wild EER with whole speakers resampled, not single clips.

  python scripts/speaker_bootstrap.py --index test_inthewild.csv --scores DIR [DIR ...]

Clips of one speaker are not independent, so clip-level intervals are too narrow.
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from detector.metrics import eer  # noqa: E402

MODELS = ("only19", "noaug", "main", "plus", "control", "modern")
PAIRS = (("noaug", "main"), ("only19", "main"), ("main", "plus"), ("plus", "control"), ("control", "modern"), ("plus", "modern"))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--n", type=int, default=1000)
    a = p.parse_args()
    speaker = {r["utt"]: r["speaker"] for r in csv.DictReader(open(a.index)) if r["condition"] == "clean"}
    scores, order = {}, None
    for m in MODELS:
        path = next(q for d in a.scores for q in glob.glob(f"{d}/{m}__test_inthewild.csv"))
        rows = sorted((r for r in csv.DictReader(open(path)) if r["condition"] == "clean"), key=lambda r: r["utt"])
        assert order in (None, [r["utt"] for r in rows])
        order = [r["utt"] for r in rows]
        scores[m] = np.array([float(r["score"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    who = np.array([speaker[u] for u in order])
    groups = [np.flatnonzero(who == s) for s in sorted(set(who))]
    rng, boot = np.random.default_rng(0), {m: [] for m in MODELS}
    for _ in range(a.n):
        i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        for m in MODELS:
            s = scores[m][i]
            boot[m].append(eer(s[y[i] == 1], s[y[i] == 0])[0])
    boot = {m: np.array(v) for m, v in boot.items()}
    ci = lambda v: [float(q) for q in np.quantile(v, [.025, .975])]  # noqa: E731
    point = {m: float(eer(scores[m][y == 1], scores[m][y == 0])[0]) for m in MODELS}
    out = {"speakers": len(groups), "clips": len(y), "resamples": a.n,
           "eer": {m: {"eer": point[m], "ci95": ci(boot[m])} for m in MODELS},
           "difference": {f"{b} - {c}": {"diff": point[b] - point[c], "ci95": ci(boot[b] - boot[c])} for b, c in PAIRS}}
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "v3", "speaker_bootstrap.json"), "w"), indent=1)
    for k in ("eer", "difference"):
        for n, v in out[k].items():
            print(f"{n:18s} {v.get('eer', v.get('diff')) * 100:6.2f}  [{v['ci95'][0] * 100:.2f}, {v['ci95'][1] * 100:.2f}]")
