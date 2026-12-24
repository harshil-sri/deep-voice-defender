"""Kaggle T4 x2 kernel: one training job per GPU, then score each on the benchmark.

The JOBS slot is "name:extra args;name:extra args" (at most one per GPU). ALSO_SCORE is an
optional space-separated list of earlier runs whose best.pt is scored first, on the last GPU.
"""

import glob
import os
import shlex
import subprocess
import sys
import threading

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "soundfile"], check=True)
JOBS = [j.split(":", 1) for j in "__JOBS__".split(";")]
COMMON = "__COMMON__"
ALSO = [] if "__ALSO" in "__ALSO_SCORE__" else "__ALSO_SCORE__".split()
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/detector/train.py", recursive=True)[0]))
DATA = ",".join(sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train_*.i16", recursive=True)}))
BENCH = os.path.dirname(glob.glob("/kaggle/input/**/test_inthewild.i16", recursive=True)[0])
CALIB = ",".join(p[:-4] for p in glob.glob("/kaggle/input/**/calib_*.i16", recursive=True))
OUT = "/kaggle/working"
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, CODE, DATA, BENCH, flush=True)


def start(name, extra, gpu):
    cmd = (f"{sys.executable} -m detector.train --data {DATA} --bench {BENCH} --out {OUT}/runs/{name} {COMMON} {extra}"
           f" --extra_select '{CALIB}'"
           f" && {sys.executable} -m detector.score --ckpt {OUT}/runs/{name}/best.pt --bench {BENCH}"
           f" --out {OUT}/results --name {name} --extra '{CALIB}'")
    if gpu == len(JOBS) - 1:
        for run in reversed(ALSO):
            ckpt = glob.glob(f"/kaggle/input/**/runs/{run}/best.pt", recursive=True)[0]
            cmd = (f"{sys.executable} -m detector.score --ckpt {ckpt} --bench {BENCH} --out {OUT}/results"
                   f" --name {run} --extra '{CALIB}' && {cmd}")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": CODE, "OMP_NUM_THREADS": "1",
           "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    p = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], cwd=OUT, env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)

    def pump():
        for line in p.stdout:
            print(f"[{name}] {line}", end="", flush=True)
        print(f"EXIT {name} code {p.wait()}", flush=True)

    t = threading.Thread(target=pump)
    t.start()
    return t


# Fetch the weights once so the two processes do not race for the download.
subprocess.run([sys.executable, "-c", "from transformers import Wav2Vec2Model as M; "
                "M.from_pretrained('facebook/wav2vec2-xls-r-300m')"], check=True)
threads = []
for g, (name, extra) in enumerate(JOBS):
    print("START", name, shlex.split(extra), "gpu", g, flush=True)
    threads.append(start(name, extra, g))
for t in threads:
    t.join()
print("ALL DONE", flush=True)
