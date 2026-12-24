"""Inference path, using a tiny random model so it needs no weights."""

import io
import json

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")
from fastapi.testclient import TestClient  # noqa: E402
from transformers import Wav2Vec2Config  # noqa: E402

from detector import api  # noqa: E402
from detector.audio import SR  # noqa: E402
from detector.calibrate import fit, probability_fake, verdict  # noqa: E402
from detector.model import Detector, save  # noqa: E402
from detector.predict import windows  # noqa: E402


def clip(seconds, sr=SR, fmt="WAV", subtype=None, gain=0.2):
    t = np.arange(int(seconds * sr)) / sr
    x = gain * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2
    b = io.BytesIO()
    sf.write(b, x.astype(np.float32), sr, format=fmt, subtype=subtype)
    return b.getvalue()


def test_calibration_direction_and_band():
    rng = np.random.default_rng(0)
    s = np.concatenate([rng.normal(2, 1, 4000), rng.normal(-2, 1, 4000)])
    y = np.r_[np.ones(4000), np.zeros(4000)]
    c = fit(s, y)
    assert c["fake_below"] <= c["eer_threshold"] <= c["real_above"]
    assert probability_fake(-4, c) > 0.95 and probability_fake(4, c) < 0.05
    assert [verdict(v, c) for v in (-6, c["eer_threshold"], 6)] == ["fake", "uncertain", "real"]


def test_windows_cover_the_whole_clip():
    x = np.arange(11 * SR, dtype=np.float32)
    b, starts = windows(x)
    assert starts[0] == 0 and b[-1][-1] >= len(x) - SR // 2 - 1 and b.shape[1] == 4 * SR
    b, starts = windows(np.arange(100 * SR, dtype=np.float32))
    assert len(b) == 15 and starts[0] == 0 and b[-1][-1] == 100 * SR - 1


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    cfg = Wav2Vec2Config(conv_dim=(16,) * 7, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, do_stable_layer_norm=True, feat_extract_norm="layer").to_dict()
    save(Detector(2, config=cfg, pretrained=False), str(d / "best.pt"))
    (d / "calibration.json").write_text(json.dumps(
        {"scale": 1, "bias": 0, "eer_threshold": 0, "fake_below": -1, "real_above": 1}))
    mp = pytest.MonkeyPatch()
    mp.setenv("DVD_MODEL_DIR", str(d))
    with TestClient(api.app) as c:
        yield c
    mp.undo()


def test_one_odd_window_does_not_flip_a_long_recording(client, monkeypatch):
    predictor = api.state["predictor"]
    cases = {(-9.0, *[3.0] * 9): "real", (9.0, *[-3.0] * 9): "fake", (-3.0, 3.0): "uncertain"}
    for scores, want in cases.items():
        monkeypatch.setattr(predictor, "score_windows", lambda batch, s=scores: np.array(s))
        assert predictor(clip(8))["verdict"] == want


def test_calibration_balances_files(tmp_path):
    from detector.calibrate import read_balanced
    for name, n in (("a", 50), ("b", 10)):
        rows = "\n".join(f"{label},{i}" for label in (0, 1) for i in range(n))
        (tmp_path / name).write_text("label,score\n" + rows + "\n")
    s, y = read_balanced([tmp_path / "a", tmp_path / "b"])
    assert len(s) == 40 and y.sum() == 20


@pytest.mark.parametrize("args", [dict(), dict(sr=44100), dict(sr=48000, fmt="OGG", subtype="OPUS"),
                                  dict(sr=44100, fmt="MP3", subtype="MPEG_LAYER_III")])
def test_formats(client, args):
    r = client.post("/analyze", files={"file": ("a", clip(7, **args))})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["verdict"] in ("real", "fake", "uncertain") and 0 <= j["probability_fake"] <= 1
    assert abs(j["seconds"] - 7) < 0.2 and len(j["windows"]) >= 2


@pytest.mark.parametrize("data", [b"", b"not audio at all", clip(0.3), clip(5, gain=0.0)])
def test_bad_input_is_a_clear_422(client, data):
    r = client.post("/analyze", files={"file": ("a", data)})
    assert r.status_code == 422 and r.json()["detail"]
