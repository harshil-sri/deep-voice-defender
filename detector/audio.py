"""Audio loading, edge trimming and class-symmetric channel augmentation.

Everything here runs on 16 kHz mono float32. Codecs go through libsndfile in
memory (no ffmpeg subprocess), which is fast enough to run inside data workers.
The same functions build the training batches, the corrupted test conditions
and the inference input, so the three can never drift apart.
"""

import io

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, firwin2, resample_poly

SR = 16000


def to_mono16k(x, sr):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x


def trim_edges(x, top_db=40.0, frame=400, hop=160, keep=800):
    """Drop leading/trailing silence, keeping 50 ms either side.

    ASVspoof spoofs carry less edge silence than real recordings, so leaving it
    in lets a model score well by measuring silence instead of listening.
    """
    if len(x) < 4 * frame:
        return x
    n = 1 + (len(x) - frame) // hop
    csum = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    start = np.arange(n) * hop
    rms = np.sqrt((csum[start + frame] - csum[start]) / frame + 1e-12)
    active = np.where(rms > rms.max() * 10 ** (-top_db / 20))[0]
    if len(active) == 0:
        return x
    a = max(0, active[0] * hop - keep)
    b = min(len(x), active[-1] * hop + frame + keep)
    return x[a:b] if b - a >= 4 * frame else x


def fit_length(x, n, rng=None):
    """Crop (random if rng, else centred) or repeat-pad to n samples."""
    if len(x) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(x) < n:
        return np.tile(x, n // len(x) + 1)[:n]
    s = int(rng.integers(0, len(x) - n + 1)) if rng is not None else (len(x) - n) // 2
    return x[s:s + n]


def _match(y, n):
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def opus(x, kbps):
    """Ogg/Opus round trip, the codec WhatsApp and Telegram voice notes use."""
    level = float(np.clip(1.0 - (kbps - 6.0) / 250.0, 0.0, 1.0))
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1), SR, format="OGG", subtype="OPUS", compression_level=level)
    buf.seek(0)
    y, sr = sf.read(buf, dtype="float32")
    return _match(to_mono16k(y, sr), len(x))


def mp3(x, level):
    """MP3 round trip; level 0 (best) to 1 (most compressed)."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1), SR, format="MP3", subtype="MPEG_LAYER_III",
             compression_level=float(level))
    buf.seek(0)
    y, sr = sf.read(buf, dtype="float32")
    return _match(to_mono16k(y, sr), len(x))


def phone(x):
    """Narrow-band telephone channel: 8 kHz with mu-law companding."""
    y = np.clip(resample_poly(x, 1, 2), -1, 1)
    comp = np.sign(y) * np.log1p(255 * np.abs(y)) / np.log(256)
    comp = np.round(comp * 127) / 127
    y = np.sign(comp) * (np.power(256.0, np.abs(comp)) - 1) / 255
    return _match(resample_poly(y, 2, 1).astype(np.float32), len(x))


def add_noise(x, snr_db, rng, colour=None):
    """Additive coloured noise; colour 0 white, 1 pink-ish, 2 brown-ish."""
    colour = float(rng.uniform(0, 2)) if colour is None else colour
    spec = np.fft.rfft(rng.standard_normal(len(x)))
    f = np.maximum(np.fft.rfftfreq(len(x), 1 / SR), 20.0)
    noise = np.fft.irfft(spec * f ** (-colour / 2), n=len(x))
    p_x, p_n = np.mean(x ** 2) + 1e-10, np.mean(noise ** 2) + 1e-20
    return (x + noise * np.sqrt(p_x / p_n / 10 ** (snr_db / 10))).astype(np.float32)


def reverb(x, rng):
    """Synthetic room: direct path plus an exponentially decaying noise tail."""
    t60 = rng.uniform(0.1, 0.6)
    n = int(t60 * SR)
    rir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n) * rng.uniform(0.02, 0.15)
    rir[0] = 1.0
    return _match(fftconvolve(x, rir).astype(np.float32), len(x))


def rawboost_like(x, rng):
    """Random filtering of the signal and its powers, plus impulsive noise.

    A compact take on RawBoost (Tak et al., 2022), not the reference code.
    """
    out = np.zeros_like(x)
    for order in range(1, int(rng.integers(2, 5))):
        pts = np.sort(rng.uniform(0.02, 0.98, 6))
        gains = 10 ** (rng.uniform(-20, 5, 8) / 20)
        h = firwin2(65, np.concatenate([[0], pts, [1]]), gains)
        gain = 1.0 if order == 1 else 10 ** (rng.uniform(-30, -12) / 20)
        out = out + gain * fftconvolve(np.sign(x) * np.abs(x) ** order, h, mode="same")
    k = int(len(x) * rng.uniform(0, 0.05))
    if k:
        idx = rng.choice(len(x), k, replace=False)
        out[idx] += out[idx] * rng.uniform(-1, 1, k) * rng.uniform(0.1, 1.0)
    return out.astype(np.float32)


def peak_safe(x):
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return x / m * 0.99 if m > 0.99 else x


def augment(x, rng, p_clean=0.3):
    """Training-time augmentation. It never sees the label, by design."""
    x = peak_safe(x * 10 ** (rng.uniform(-12, 6) / 20))
    if rng.random() < p_clean:
        return x
    if rng.random() < 0.35:
        x = rawboost_like(x, rng)
    if rng.random() < 0.25:
        x = reverb(x, rng)
    if rng.random() < 0.45:
        x = add_noise(x, rng.uniform(5, 30), rng)
    x = peak_safe(x)
    if rng.random() < 0.65:
        kind = rng.choice(["opus", "mp3", "phone"], p=[0.6, 0.2, 0.2])
        if kind == "opus":
            x = opus(x, float(rng.uniform(6, 48)))
        elif kind == "mp3":
            x = mp3(x, rng.uniform(0.3, 0.95))
        else:
            x = phone(x)
    return peak_safe(x)


# Fixed test-time conditions. The seed is derived per clip so every model is
# scored on byte-identical audio.
CONDITIONS = ("clean", "opus16", "noise15", "phone", "opus16_noise15")


def corrupt(x, condition, seed):
    rng = np.random.default_rng(seed)
    x = peak_safe(x)
    if condition == "clean":
        return x
    if condition == "opus16":
        return peak_safe(opus(x, 16))
    if condition == "noise15":
        return peak_safe(add_noise(x, 15, rng))
    if condition == "phone":
        return peak_safe(phone(x))
    if condition == "opus16_noise15":
        return peak_safe(opus(peak_safe(add_noise(x, 15, rng)), 16))
    raise ValueError(condition)
