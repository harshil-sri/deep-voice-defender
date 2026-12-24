"""Check one audio file.  python -m detector.predict voice_note.opus

Reads wav, flac, mp3 and ogg/opus (WhatsApp, Telegram) directly; anything else,
such as m4a, goes through ffmpeg if it is installed.
"""

import argparse
import io
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from detector.audio import SR, fit_length, to_mono16k, trim_edges
from detector.calibrate import probability_fake, verdict_from_probability

WINDOW, HOP = 4 * SR, 2 * SR
MAX_WINDOWS = 15  # longer recordings are sampled evenly, which keeps CPU time bounded
MAX_SECONDS = 120
MIN_SECONDS = 1.0


class AudioError(ValueError):
    """The input cannot be judged (unreadable, silent or too short)."""


def decode(data):
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32")
    except Exception:
        if not shutil.which("ffmpeg"):
            raise AudioError("Unsupported format. Use wav, flac, mp3 or ogg/opus, or install ffmpeg.") from None
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe", "-i", f.name,
                                "-t", str(MAX_SECONDS), "-ac", "1", "-ar", str(SR), "-f", "wav", "pipe:1"],
                               capture_output=True, timeout=60)
        finally:
            os.unlink(f.name)
        if r.returncode or not r.stdout:
            raise AudioError("Could not read this file as audio.") from None
        x, sr = sf.read(io.BytesIO(r.stdout), dtype="float32")
    return to_mono16k(x, sr)


def windows(x):
    """Overlapping 4 s windows; short clips are repeat-padded as in training."""
    if len(x) <= WINDOW:
        return np.stack([fit_length(x, WINDOW)]), [0.0]
    starts = list(range(0, len(x) - WINDOW + 1, HOP))
    if starts[-1] + WINDOW < len(x) - SR // 2:
        starts.append(len(x) - WINDOW)
    if len(starts) > MAX_WINDOWS:
        starts = np.linspace(0, len(x) - WINDOW, MAX_WINDOWS).astype(int).tolist()
    return np.stack([x[s:s + WINDOW] for s in starts]), [s / SR for s in starts]


class Predictor:
    def __init__(self, model_dir="models/detector", device=None):
        import torch

        from detector.model import load

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.info = load(os.path.join(model_dir, "best.pt"), self.device)
        with open(os.path.join(model_dir, "calibration.json")) as f:
            self.cal = json.load(f)

    def score_windows(self, batch):
        with self.torch.inference_mode():
            return np.concatenate([
                self.model(self.torch.from_numpy(batch[i:i + 8]).to(self.device)).float().cpu().numpy()
                for i in range(0, len(batch), 8)])

    def __call__(self, data):
        """data: file path or raw bytes -> JSON-ready dict."""
        if isinstance(data, (str, os.PathLike)):
            with open(data, "rb") as f:
                data = f.read()
        x = decode(data)
        seconds = len(x) / SR
        x = trim_edges(x[:MAX_SECONDS * SR])
        if len(x) < MIN_SECONDS * SR:
            raise AudioError(f"Need at least {MIN_SECONDS:.0f} second of speech.")
        if not np.isfinite(x).all() or np.sqrt(np.mean(x ** 2)) < 1e-4:
            raise AudioError("The recording is silent.")
        batch, starts = windows(x)
        scores = self.score_windows(np.ascontiguousarray(batch, dtype=np.float32))
        probs = [probability_fake(v, self.cal) for v in scores]
        # The median, so one odd window cannot flip a long recording. Two windows that
        # disagree land near 0.5, which is "uncertain".
        p = float(np.median(probs))
        return {
            "verdict": verdict_from_probability(p, self.cal),
            "probability_fake": round(p, 4),
            "seconds": round(seconds, 2),
            "analysed_seconds": round(len(x) / SR, 2),
            "windows": [{"start": round(s, 2), "probability_fake": round(v, 4)} for s, v in zip(starts, probs)],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Is this voice recording real or AI-generated?")
    p.add_argument("files", nargs="+")
    p.add_argument("--model_dir", default="models/detector")
    a = p.parse_args()
    predictor = Predictor(a.model_dir)
    for path in a.files:
        try:
            print(json.dumps({"file": os.path.basename(path), **predictor(path)}, indent=1))
        except AudioError as e:
            print(json.dumps({"file": os.path.basename(path), "error": str(e)}))
