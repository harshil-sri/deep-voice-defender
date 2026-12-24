"""Kaggle GPU kernel: score the v1 CNN and the 15 grid CNNs.

1. official protocol: full ASVspoof 2019 LA dev + eval, exactly as trained
2. shared benchmark:  the same stores the XLS-R detector is scored on
"""

import glob
import json
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "soundfile"], check=True)


def find(pattern, exclude="\0"):
    hits = [p for p in sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)) if exclude not in p]
    if not hits:
        sys.exit(f"FATAL: {pattern} is not mounted")
    return hits


REPO, OUT = "/kaggle/working/repo", "/kaggle/working/results"
shutil.copytree(os.path.dirname(os.path.dirname(find("detector/audio.py")[0])), REPO, dirs_exist_ok=True)
os.makedirs(f"{REPO}/data/raw/LA", exist_ok=True)
os.symlink(os.path.dirname(find("ASVspoof2019_LA_cm_protocols")[0]), f"{REPO}/data/raw/LA/LA")
os.symlink(os.path.dirname(find("mel_stats.npz")[0]), f"{REPO}/data/processed")
BENCH = os.path.dirname(find("test_inthewild.i16")[0])
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from detector.score import TESTS, evaluate as bench_evaluate  # noqa: E402
from detector.store import Store  # noqa: E402
from src.preprocessing import load_mel_stats, pad_or_trim, waveform_to_logmel  # noqa: E402

_store = None


def _init(root, name):
    global _store
    _store = Store(root, name)


def _mel(i):
    return waveform_to_logmel(pad_or_trim(_store.wave(i))).astype(np.float16)


def mels(name):
    n = len(Store(BENCH, name))
    out = np.empty((n, 128, 128), np.float16)
    with Pool(os.cpu_count(), _init, (BENCH, name)) as pool:
        for i, m in enumerate(pool.imap(_mel, range(n), chunksize=64)):
            out[i] = m
    print("mels", name, out.shape, flush=True)
    return out


if __name__ == "__main__":
    MELS = {n: mels(n) for n in ("select",) + TESTS}  # before TF starts, so fork is safe
    import tensorflow as tf

    from src.evaluate import evaluate as official_evaluate

    print("GPU", tf.config.list_physical_devices("GPU"), flush=True)
    stats = load_mel_stats()
    assert stats, "global mel stats missing"

    def scorer(model, minmax):
        def fn(store):
            name = os.path.basename(store.path)[:-4]
            out = []
            for i in range(0, len(store), 256):
                x = MELS[name][i:i + 256].astype(np.float32)
                if minmax:  # v1 preprocessing
                    lo, hi = x.min((1, 2), keepdims=True), x.max((1, 2), keepdims=True)
                    x = (x - lo) / (hi - lo + 1e-8)
                else:
                    x = (x - stats[0]) / stats[1]
                out.append(model.predict_on_batch(x[..., None]).ravel())
            return np.concatenate(out)
        return fn

    runs = [(os.path.basename(os.path.dirname(p)), p) for p in find("best.keras", exclude="deepvoice-defender-prep")]
    runs += [("cnn_v1", p) for p in glob.glob("/kaggle/input/**/deep_voice_defender_v1_fixed.keras", recursive=True)]
    print(len(runs), "models", [r for r, _ in runs], flush=True)
    failed = {}
    for run, path in runs:
        try:
            model = tf.keras.models.load_model(path, compile=False)
            bench_evaluate(scorer(model, run == "cnn_v1"), BENCH, OUT + "/bench", run)
            if run != "cnn_v1":
                for split in ("dev", "eval"):
                    official_evaluate(path, split, "clean", out_root=OUT, run=run)
        except Exception as e:
            failed[run] = repr(e)
            print("FAILED", run, e, flush=True)
    shutil.rmtree(REPO, ignore_errors=True)
    print("DONE", json.dumps({"scored": len(runs) - len(failed), "failed": failed}), flush=True)
