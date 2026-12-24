"""Do the CNN baselines listen to the voice or to the silence around it?

Scores the same clips three ways through the CNNs' own preprocessing:
  native        as trained: first 4 s, zero-padded
  trimmed       edge silence removed, then zero-padded
  trimmed_rep   edge silence removed, then repeat-padded (no zeros at all)

  python scripts/silence_test.py --stats mel_stats.npz [--itw file.parquet]
"""

import argparse
import io
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detector.audio import fit_length, to_mono16k, trim_edges  # noqa: E402
from detector.metrics import eer, eer_ci  # noqa: E402
from src.preprocessing import AUDIO_LEN, pad_or_trim, waveform_to_logmel  # noqa: E402

LA = "data/raw/LA/LA"


def three_mels(raw):
    x = to_mono16k(*sf.read(io.BytesIO(raw), dtype="float32"))
    t = trim_edges(x)
    return np.stack([waveform_to_logmel(v) for v in
                     (pad_or_trim(x), pad_or_trim(t), fit_length(t[:AUDIO_LEN], AUDIO_LEN))]), len(x), len(t)


def asv19_eval(n):
    rows = [ln.split() for ln in open(f"{LA}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt")]
    rng = np.random.default_rng(1)
    for key in ("bonafide", "spoof"):
        pick = [r for r in rows if r[4] == key]
        for i in rng.permutation(len(pick))[:n]:
            with open(f"{LA}/ASVspoof2019_LA_eval/flac/{pick[i][1]}.flac", "rb") as f:
                yield f.read(), int(key == "bonafide")


def itw(path, n):
    import pyarrow.parquet as pq
    got = {0: 0, 1: 0}
    for b in pq.ParquetFile(path).iter_batches(batch_size=64):
        for r in b.to_pylist():
            y = int(str(r["label"]) == "0")
            if got[y] < n:
                got[y] += 1
                yield r["audio"]["bytes"], y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stats", required=True)
    p.add_argument("--itw")
    p.add_argument("--n", type=int, default=700, help="clips per class")
    p.add_argument("--models", default="results/kaggle_sessions/1/models")
    p.add_argument("--runs", default="dvd_none_seed42,dvd_full_seed456,dvd_noise_seed123,dvd_opus_seed42")
    p.add_argument("--out", default="results/silence_test.json")
    a = p.parse_args()
    st = np.load(a.stats)
    mean, std = float(st["mean"]), float(st["std"])

    sets = {"asvspoof2019_eval": list(asv19_eval(a.n))}
    if a.itw:
        sets["InTheWild"] = list(itw(a.itw, a.n))
    prepared = {}
    with Pool(8) as pool:
        for k, items in sets.items():
            res = pool.map(three_mels, [r for r, _ in items], chunksize=8)
            y = np.array([v for _, v in items])
            removed = np.array([(b - c) / 16000 for _, b, c in res])
            print(k, "clips", len(y), "median edge silence removed: real %.2fs, fake %.2fs"
                  % (np.median(removed[y == 1]), np.median(removed[y == 0])), flush=True)
            prepared[k] = (np.stack([m for m, _, _ in res]), y, removed)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    out = {"mel_stats": [mean, std]}
    for k, (m, y, removed) in prepared.items():
        # how well does silence length alone, with no model, separate the classes?
        out[k] = {"silence_length_only_eer": eer(removed[y == 1], removed[y == 0])[0]}
        print(k, "silence length alone: EER %.1f%%" % (100 * out[k]["silence_length_only_eer"]))
    for run in a.runs.split(","):
        model = tf.keras.models.load_model(f"{a.models}/{run}/best.keras", compile=False)
        for k, (m, y, _) in prepared.items():
            row = {}
            for j, v in enumerate(("native", "trimmed", "trimmed_rep")):
                s = np.concatenate([model.predict_on_batch(((m[i:i + 128, j] - mean) / std)[..., None]).ravel()
                                    for i in range(0, len(y), 128)])
                row[v] = {"eer": eer(s[y == 1], s[y == 0])[0], "ci95": eer_ci(s[y == 1], s[y == 0])}
            out[k][run] = row
            print(f"{k:18s} {run:20s}", "  ".join(f"{v} {r['eer'] * 100:5.1f}%" for v, r in row.items()), flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
