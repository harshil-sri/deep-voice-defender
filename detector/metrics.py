"""EER, threshold-based error rates and bootstrap intervals (score: higher = real)."""

import numpy as np


def eer(real, spoof):
    """Equal error rate and the threshold where it occurs."""
    real, spoof = np.sort(np.asarray(real, float)), np.sort(np.asarray(spoof, float))
    if len(real) == 0 or len(spoof) == 0:
        return float("nan"), float("nan")
    t = np.unique(np.concatenate([real, spoof]))
    t = np.append(t, t[-1] + 1.0)
    frr = np.searchsorted(real, t, side="left") / len(real)        # real scored below t
    far = 1.0 - np.searchsorted(spoof, t, side="left") / len(spoof)  # spoof scored at/above t
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(t[i])


def at_threshold(real, spoof, t):
    """What a user meets at one fixed cut-off, unlike EER which re-tunes per set."""
    real, spoof = np.asarray(real), np.asarray(spoof)
    return {"real_called_fake": float((real < t).mean()) if len(real) else None,
            "fake_called_real": float((spoof >= t).mean()) if len(spoof) else None}


def eer_ci(real, spoof, n=200, seed=0):
    rng = np.random.default_rng(seed)
    real, spoof = np.asarray(real), np.asarray(spoof)
    v = [eer(rng.choice(real, len(real)), rng.choice(spoof, len(spoof)))[0] for _ in range(n)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
