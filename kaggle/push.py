"""Stage and push Kaggle jobs for the detector (default account only).

  python kaggle/push.py code "message"                    refresh the code dataset
  python kaggle/push.py kernel SLUG SCRIPT [--gpu] [--set PART=train] [--kernels a,b]
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile

USER = "harshilsrivastav"
CODE = f"{USER}/deep-voice-defender-code"
LA19 = "anishsarkar22/asvpoof-2019-dataset-la"


def cli(*a):
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
    subprocess.run([os.path.expanduser("~/.venvs/dvd-tools/bin/kaggle"), *a], check=True, env=env)


p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["code", "kernel"])
p.add_argument("args", nargs="+")
p.add_argument("--gpu", action="store_true")
p.add_argument("--set", action="append", default=[])
p.add_argument("--kernels", default="")
p.add_argument("--datasets", default="")
a = p.parse_args()

with tempfile.TemporaryDirectory() as d:
    if a.cmd == "code":
        files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
        for f in filter(lambda f: f.endswith((".py", ".md", ".txt")) and not f.startswith("results/"), files):
            os.makedirs(os.path.join(d, os.path.dirname(f)), exist_ok=True)
            shutil.copy(f, os.path.join(d, f))
        with open(f"{d}/dataset-metadata.json", "w") as f:
            json.dump({"title": "deep-voice-defender-code", "id": CODE, "licenses": [{"name": "MIT"}]}, f)
        cli("datasets", "version", "-p", d, "--dir-mode", "zip", "-m", a.args[0])
    else:
        slug, script = a.args
        src = open(script).read()
        for kv in a.set:
            k, v = kv.split("=", 1)
            assert f"__{k}__" in src, f"{script} has no __{k}__ slot"
            src = src.replace(f"__{k}__", v)
        with open(f"{d}/run.py", "w") as f:
            f.write(src)
        with open(f"{d}/kernel-metadata.json", "w") as f:
            json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
                       "kernel_type": "script", "is_private": True, "enable_gpu": a.gpu, "enable_internet": True,
                       "dataset_sources": [CODE, LA19] + [x for x in a.datasets.split(",") if x],
                       "competition_sources": [],
                       "kernel_sources": [f"{USER}/{k}" for k in a.kernels.split(",") if k]}, f)
        # T4 x2: current PyTorch builds no longer support the P100
        cli("kernels", "push", "-p", d, *(["--accelerator", "NvidiaTeslaT4"] if a.gpu else []))
