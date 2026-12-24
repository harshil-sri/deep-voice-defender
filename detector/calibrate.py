"""Fit probability calibration and the "uncertain" band on the select set only.

  python -m detector.calibrate results/v3/scores/NAME__select.csv --out models/NAME/calibration.json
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
    return float(1 / (1 + np.exp(cal["scale"] * score + cal["bias"])))


def verdict(score, cal):
    if score < cal["fake_below"]:
        return "fake"
    return "real" if score > cal["real_above"] else "uncertain"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scores_csv")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.scores_csv) as f:
        rows = list(csv.DictReader(f))
    cal = fit([float(r["score"]) for r in rows], [int(r["label"]) for r in rows])
    with open(a.out, "w") as f:
        json.dump(cal, f, indent=1)
    print(json.dumps(cal, indent=1))
