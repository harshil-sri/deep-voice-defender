"""Score a checkpoint on every benchmark store and write per-clip scores.

  python -m detector.score --ckpt runs/main/best.pt --bench STORE --out results/v3 --name xlsr_main

The threshold is fixed on the `select` store. Test stores are only ever read
here, after training has finished.
"""

import argparse
import csv
import json
import os

import numpy as np

from detector.metrics import at_threshold, eer, eer_ci
from detector.store import Store

TESTS = ("test_inthewild", "test_sonar", "test_asv19", "test_other")


def summarise(store, scores, threshold, ci=True):
    """Metrics per corpus x condition."""
    out = {}
    keys = np.array([f"{r['corpus']}|{r['condition']}" for r in store.rows])
    for k in sorted(set(keys)):
        m = keys == k
        real, spoof = scores[m & (store.labels == 1)], scores[m & (store.labels == 0)]
        e, _ = eer(real, spoof)
        out[k] = {"n_real": len(real), "n_spoof": len(spoof), "eer": e, **at_threshold(real, spoof, threshold)}
        if ci and len(real) and len(spoof):
            out[k]["eer_ci95"] = eer_ci(real, spoof)
    return out


def write_scores(path, store, scores):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utt", "corpus", "condition", "attack", "label", "score"])
        for r, s in zip(store.rows, scores):
            w.writerow([r["utt"], r["corpus"], r["condition"], r["attack"], r["label"], f"{s:.5f}"])


def evaluate(score_fn, bench, out, name, extra=()):
    """score_fn(store) -> scores (higher = real). Shared by every model family.
    `extra` stores are scored and written out, but kept apart from the test results."""
    select = Store(bench, "select")
    s = score_fn(select)
    threshold = eer(s[select.labels == 1], s[select.labels == 0])[1]
    write_scores(f"{out}/scores/{name}__select.csv", select, s)
    result = {"name": name, "threshold": threshold, "select": summarise(select, s, threshold, ci=False), "test": {}}
    for st in extra:
        s = score_fn(st)
        write_scores(f"{out}/scores/{name}__{st.name}.csv", st, s)
        result.setdefault("extra", {}).update(summarise(st, s, threshold))
    for t in TESTS:
        store = Store(bench, t)
        s = score_fn(store)
        write_scores(f"{out}/scores/{name}__{t}.csv", store, s)
        result["test"].update(summarise(store, s, threshold))
    os.makedirs(f"{out}/eval", exist_ok=True)
    with open(f"{out}/eval/{name}.json", "w") as f:
        json.dump(result, f, indent=1)
    for k, v in result["test"].items():
        print(f"{name} {k:34s} EER {v['eer'] * 100:6.2f}%  real->fake {v['real_called_fake']}  "
              f"fake->real {v['fake_called_real']}", flush=True)
    return result


if __name__ == "__main__":
    import torch

    from detector.model import load
    from detector.train import score_store

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--bench", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--extra", default="", help="more stores to score (path/name, comma separated)")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load(a.ckpt, dev)
    evaluate(lambda st: score_store(model, st, dev, batch=96), a.bench, a.out, a.name,
             [Store(*q.rsplit("/", 1)) for q in a.extra.split(",") if q])
