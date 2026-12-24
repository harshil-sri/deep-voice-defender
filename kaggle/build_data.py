"""Kaggle CPU kernel: build the training store or the shared benchmark store.

  PART=train   ASVspoof 2019 LA train + a balanced ASVspoof 5 train subset
  PART=extra   more training data: CVoiceFake (Common Voice, 5 languages) and ODSS
  PART=modern  MLAAD-tiny for training, plus a small set of commercial TTS systems and
               YouTube speech for calibration (disjoint systems, speakers and sources)
  PART=bench   selection set (ASVspoof 5 dev, unseen attacks) and every test set,
               each under the fixed conditions in detector.audio.CONDITIONS

Test corpora are never read by PART=train.
"""

import glob
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from threading import Semaphore

PART = os.environ.get("PART", "__PART__")
PREFLIGHT = False
OUT = os.environ.get("OUT", "/kaggle/working/store")
TMP = os.environ.get("DVD_TMP", "/tmp/dvd")

if os.path.isdir("/kaggle"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "soundfile", "huggingface_hub"], check=True)
    code = [os.path.dirname(os.path.dirname(p)) for p in
            glob.glob("/kaggle/input/**/detector/audio.py", recursive=True)]
    sys.path.insert(0, code[0])

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from detector.audio import CONDITIONS, corrupt, to_mono16k, trim_edges  # noqa: E402
from detector.store import Writer, to_i16  # noqa: E402

ASV5 = "https://huggingface.co/datasets/jungjee/asvspoof5/resolve/main/"
MAX_TRAIN = 5 * 16000
MAX_TEST = 10 * 16000
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


def decode(raw, cap):
    x, sr = sf.read(io.BytesIO(raw), dtype="float32")
    return trim_edges(to_mono16k(x, sr))[:cap]


def job_train(a):
    raw, meta = a
    try:
        x = decode(raw, 10 ** 9)
        if len(x) > MAX_TRAIN:  # fixed per-clip segment; random 4 s crops are taken from it later
            s = np.random.default_rng(zlib.crc32(meta["utt"].encode())).integers(0, len(x) - MAX_TRAIN)
            x = x[s:s + MAX_TRAIN]
        return [(to_i16(x), {**meta, "condition": "clean"})] if len(x) >= 8000 else []
    except Exception as e:
        return [("ERR", f"{meta['utt']}: {e}")]


def job_test(a):
    raw, meta, conditions = a
    try:
        x = decode(raw, MAX_TEST)
        if len(x) < 8000:
            return []
        seed = zlib.crc32(meta["utt"].encode())
        return [(to_i16(corrupt(x, c, seed)), {**meta, "condition": c}) for c in conditions]
    except Exception as e:
        return [("ERR", f"{meta['utt']}: {e}")]


def run(name, items, fn):
    w, counts, errs = Writer(OUT, name), Counter(), []
    # imap drains its input as fast as it can; the semaphore caps clips in flight
    # so a multi-GB corpus is never held in RAM at once.
    gate = Semaphore(512)

    def gated():
        for item in items:
            gate.acquire()
            yield item

    with Pool(os.cpu_count()) as pool:
        for res in pool.imap_unordered(fn, gated()):
            gate.release()
            for pcm, meta in res:
                if isinstance(pcm, str):
                    errs.append(meta)
                    continue
                w.add(pcm, **meta)
                counts[(meta["corpus"], meta["condition"], "real" if meta["label"] else "spoof")] += 1
    w.close()
    log(name, dict(counts), "GB", round(os.path.getsize(f"{OUT}/{name}.i16") / 1e9, 2), "errors", len(errs), errs[:3])
    if not counts or len(errs) > 0.02 * sum(counts.values()):
        raise RuntimeError(f"{name}: too many failures")


# ---------------------------------------------------------------- ASVspoof 5
def asv5_protocol(split):
    os.makedirs(TMP, exist_ok=True)
    p = f"{TMP}/proto.tar"
    if not os.path.exists(p):
        subprocess.run(["curl", "-sfL", ASV5 + "ASVspoof5_protocols.tar", "-o", p], check=True)
    want = {"train": "train", "dev": "dev"}[split]
    rows = {}
    with tarfile.open(p) as t:
        for m in t:
            base = os.path.basename(m.name)
            if not m.isfile() or want not in base or "track_1" not in base and split == "dev":
                continue
            for line in io.TextIOWrapper(t.extractfile(m), "utf8", errors="ignore"):
                c = line.split()
                utt = next((v for v in c if re.fullmatch(r"[TDE]_\d{10}", v)), None)
                key = next((v for v in c if v in ("bonafide", "spoof")), None)
                if "spoof" in c:
                    key = "spoof"
                if utt and key:
                    attack = next((v for v in c if re.fullmatch(r"A\d\d", v)), "bonafide")
                    rows[utt] = {"utt": utt, "label": int(key == "bonafide"), "attack": attack,
                                 "speaker": c[0], "corpus": f"asvspoof5_{split}"}
    if len(rows) < 100_000:  # official: 182,357 train / 140,950 dev
        raise RuntimeError(f"asvspoof5 {split} protocol parsed only {len(rows)} rows")
    log(f"asvspoof5 {split} protocol", len(rows), Counter(r["attack"] for r in rows.values()).most_common(12))
    return rows


def asv5_stream(split, tars, n_real, n_attack):
    """Stream tars over HTTP and keep a class/attack-balanced subset."""
    rows, got = asv5_protocol(split), Counter()
    n_attacks = len({r["attack"] for r in rows.values()}) - 1
    for name in tars:
        p = subprocess.Popen(["curl", "-sfL", "--retry", "5", ASV5 + name], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode="r|") as t:
            for m in t:
                r = rows.get(os.path.splitext(os.path.basename(m.name))[0])
                if r is None:
                    continue
                if got[r["attack"]] >= (n_real if r["label"] else n_attack):
                    continue
                got[r["attack"]] += 1
                yield t.extractfile(m).read(), r
                if got["bonafide"] >= n_real and sum(v >= n_attack for k, v in got.items() if k != "bonafide") >= n_attacks:
                    p.kill()
                    log("asvspoof5", split, dict(got))
                    return
        log("asvspoof5", split, "after", name, dict(got))


# ------------------------------------------------------------ ASVspoof 2019
def asv19(split, n=None):
    base = os.environ.get("LA19") or os.path.dirname(sorted(
        glob.glob("/kaggle/input/**/ASVspoof2019_LA_cm_protocols", recursive=True))[0])
    proto = {"train": "train.trn", "dev": "dev.trl", "eval": "eval.trl"}[split]
    with open(f"{base}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{proto}.txt") as f:
        lines = [ln.split() for ln in f]
    if n:
        lines = [lines[i] for i in np.random.default_rng(0).permutation(len(lines))[:n]]
    for spk, utt, _, attack, key in lines:
        with open(f"{base}/ASVspoof2019_LA_{split}/flac/{utt}.flac", "rb") as f:
            yield f.read(), {"utt": utt, "label": int(key == "bonafide"), "speaker": spk,
                             "attack": "bonafide" if attack == "-" else attack, "corpus": f"asvspoof2019_{split}"}


# ------------------------------------------------ SpeechAntiSpoofingBenchmarks
def hf_bench(name, n=None, max_files=None):
    """Rows from a parquet benchmark; label column is 1 = spoof there."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo = f"SpeechAntiSpoofingBenchmarks/{name}"
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.endswith(".parquet") and "test" in f)
    tables, total = [], 0
    for f in files[:max_files]:
        path = hf_hub_download(repo, f, repo_type="dataset", local_dir=f"{TMP}/{name}")
        tables.append(path)
        total += pq.ParquetFile(path).metadata.num_rows
    keep = None if not n or n >= total else set(np.random.default_rng(0).permutation(total)[:n].tolist())
    i = -1
    for path in tables:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                i += 1
                if keep is not None and i not in keep:
                    continue
                note = json.loads(row["notes"]) if row.get("notes") else {}
                spoof = str(row["label"]) in ("1", "spoof")
                if "label" in note and (note["label"] == "spoof") != spoof:
                    raise RuntimeError(f"{name}: label column disagrees with notes at {row['path']}")
                attack = "bonafide" if not spoof else str(
                    note.get("attack") or note.get("system") or note.get("generator") or "spoof")
                if note.get("codec"):
                    attack += "|" + str(note["codec"])
                yield row["audio"]["bytes"], {
                    "utt": str(note.get("utterance_id") or row["path"]), "label": int(not spoof), "attack": attack,
                    "speaker": str(note.get("speaker") or note.get("speaker_id") or ""), "corpus": name}
        if not PREFLIGHT:
            os.remove(path)


# --------------------------------------------------------------- modern TTS
# Systems that also appear in SONAR, DFADD, CD-ADD or the calibration set, so that
# those scores stay "never heard this system".
HELD_OUT = {"MatchaTTS", "WhisperSpeech", "OpenVoiceV2", "vixTTS", "kokoro"}


def snapshot(repo):
    """Download a dataset repo once; retry because anonymous access is rate limited."""
    from huggingface_hub import snapshot_download

    d, patterns = f"{TMP}/{repo.split('/')[-1]}", os.environ.get("DVD_PATTERNS")
    for attempt in range(10):
        try:
            return snapshot_download(repo, repo_type="dataset", local_dir=d, max_workers=8,
                                     allow_patterns=patterns.split(",") if patterns else ["*.wav", "*.flac"])
        except Exception as e:
            log(repo, "attempt", attempt, repr(e)[:200])
            time.sleep(60)
    raise RuntimeError(f"could not download {repo}")


def pick(items, n):
    items = sorted(items, key=lambda x: x[1]["utt"])
    for i in np.random.default_rng(0).permutation(len(items))[:n]:
        with open(items[i][0], "rb") as f:
            yield f.read(), items[i][1]


def mlaad(n=None):
    d, items = snapshot("mueller91/MLAAD-tiny"), []
    for p in glob.glob(f"{glob.escape(d)}/original/*/*.wav"):
        utt = os.path.basename(p)[:-4]
        items.append((p, {"utt": utt, "label": 1, "attack": "bonafide", "speaker": re.sub(r"_\d+.*$", "", utt)}))
    for p in glob.glob(f"{glob.escape(d)}/fake/*/*/*.wav"):
        lang, system, name = p.split(os.sep)[-3:]
        if system not in HELD_OUT:
            items.append((p, {"utt": f"{lang}/{system}/{name[:-4]}", "label": 0, "attack": system, "speaker": ""}))
    log("mlaad systems", len({m["attack"] for _, m in items}) - 1, "files", len(items))
    for raw, m in pick(items, n):
        yield raw, {**m, "corpus": "mlaad_tiny"}


def commercial(n=None):
    names = {"el": "ElevenLabs", "po": "Amazon Polly", "hg": "Kokoro", "hu": "Hume", "lv": "Luvvoice", "sp": "Speechify"}
    d, items = snapshot("garystafford/deepfake-audio-detection"), []
    for p in glob.glob(f"{glob.escape(d)}/real/*.flac") + glob.glob(f"{glob.escape(d)}/fake/*.flac"):
        utt, real = os.path.basename(p)[:-5], os.path.basename(os.path.dirname(p)) == "real"
        items.append((p, {"utt": utt, "label": int(real), "attack": "bonafide" if real else names[utt[:2]],
                          "speaker": utt[:7]}))
    for raw, m in pick(items, n):
        yield raw, {**m, "corpus": "commercial_tts"}


def with_conditions(it, conditions):
    for raw, meta in it:
        yield raw, meta, conditions


def chain(*its):
    for it in its:
        yield from it


def build(part, s=None):
    if part == "train":
        run("train_asv19", asv19("train", s), job_train)
        run("train_asv5", asv5_stream("train", ["flac_T_aa.tar", "flac_T_ab.tar", "flac_T_ac.tar"],
                                      s or 18000, (s and s // 8) or 4500), job_train)
    elif part == "extra":  # both classes in each corpus, so corpus identity cannot reveal the label
        run("train_cvoice", hf_bench("CVoiceFake_small", s or 40000), job_train)
        run("train_odss", hf_bench("ODSS", s), job_train)
    elif part == "modern":
        run("train_modern", mlaad(s), job_train)
        run("calib_modern", with_conditions(commercial(s), CONDITIONS), job_test)
    elif part == "bench":
        run("select", with_conditions(asv5_stream("dev", ["flac_D_aa.tar", "flac_D_ab.tar"], s or 2000,
                                                  (s and s // 8) or 400), CONDITIONS), job_test)
        run("test_inthewild", with_conditions(hf_bench("InTheWild", s or 6000), CONDITIONS), job_test)
        run("test_sonar", with_conditions(hf_bench("SONAR", s), CONDITIONS), job_test)
        run("test_asv19", with_conditions(asv19("eval", s or 8000), ("clean", "opus16")), job_test)
        run("test_other", with_conditions(chain(
            hf_bench("ASVspoof2021_LA", s or 10000), hf_bench("DFADD", s or 3000), hf_bench("CD-ADD", s or 4000)),
            ("clean",)), job_test)
    else:
        sys.exit(f"unknown PART {part}")


if __name__ == "__main__":
    # Preflight every source on a few dozen clips so a broken one fails in minutes.
    final, OUT, PREFLIGHT = OUT, f"{TMP}/preflight", True
    build(PART, 40)
    log("PREFLIGHT OK")
    OUT, PREFLIGHT = final, False
    build(PART)
    log("DONE", PART)
