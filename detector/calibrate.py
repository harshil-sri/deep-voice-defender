"""Fit probability calibration and the "uncertain" band. Never on a test set.

  python -m detector.calibrate NAME__select.csv NAME__calib_modern.csv --out models/detector/calibration.json

`select` alone is too easy: the errors there are so rare that every answer looks certain.
Several files are balanced so that each (file, class) counts equally.
"""

import argparse
import csv
import json

import numpy as np
from scipy.optimize import minimize

from detector.metrics import eer


def fit(scores, labels, tail=0.02):
    """Platt scaling with both classes weighted equally (so p=0.5 means "no idea",
    not "matches the class ratio of a benchmark"), plus two decision cut-offs."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    real, spoof = scores[labels == 1], scores[labels == 0]

    def nll(p):
        z = np.exp(p[0]) * scores + p[1]
        return (np.logaddexp(0, -z[labels == 1]).mean() + np.logaddexp(0, z[labels == 0]).mean()) / 2

    r = minimize(nll, [0.0, 0.0], method="Nelder-Mead")
    e, t = eer(real, spoof)
    # call "fake" only below a score that `tail` of real clips fall under, and
    # "real" only above one that `tail` of fakes exceed; in between, say so
    return {"scale": float(np.exp(r.x[0])), "bias": float(r.x[1]), "eer_threshold": t, "select_eer": e,
            "fake_below": float(min(np.quantile(real, tail), t)),
            "real_above": float(max(np.quantile(spoof, 1 - tail), t)), "tail": tail}


def probability_fake(score, cal):
    return float(1 / (1 + np.exp(np.clip(cal["scale"] * score + cal["bias"], -60, 60))))


def verdict_from_probability(p, cal):
    if p > probability_fake(cal["fake_below"], cal):
        return "fake"
    return "real" if p < probability_fake(cal["real_above"], cal) else "uncertain"


def verdict(score, cal):
    return verdict_from_probability(probability_fake(score, cal), cal)


def read_balanced(paths, seed=0):
    cells = {}
    for i, path in enumerate(paths):
        with open(path) as f:
            for r in csv.DictReader(f):
                cells.setdefault((i, int(r["label"])), []).append(float(r["score"]))
    n, rng = min(map(len, cells.values())), np.random.default_rng(seed)
    scores = [rng.choice(v, n, replace=False) for v in cells.values()]
    return np.concatenate(scores), np.repeat([label for _, label in cells], n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scores_csv", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cal = fit(*read_balanced(a.scores_csv))
    with open(a.out, "w") as f:
        json.dump(cal, f, indent=1)
    print(json.dumps(cal, indent=1))
