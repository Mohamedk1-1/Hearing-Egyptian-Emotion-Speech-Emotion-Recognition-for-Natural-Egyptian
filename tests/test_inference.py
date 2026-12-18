import json
import os

import numpy as np
import pytest
import soundfile as sf

BUNDLE = os.environ.get("EMOTION_BUNDLE", "models/emotion_bundle")



def bundle_ready(folder):
    """model.pt exists and is the real file, not a Git LFS pointer left by a clone without `git lfs pull`."""
    path = os.path.join(folder, "model.pt")
    if not os.path.exists(path):
        return False
    with open(path, "rb") as f:
        return not f.read(64).startswith(b"version https://git-lfs")


pytestmark = pytest.mark.skipif(not bundle_ready(BUNDLE), reason="model bundle not found (or only its Git LFS pointer; run git lfs pull)")


@pytest.fixture(scope="module")
def model():
    from backend.inference import EmotionModel

    return EmotionModel(BUNDLE)


@pytest.fixture(scope="module")
def labels():
    config = json.load(open(os.path.join(BUNDLE, "config.json")))
    return config["five"] if config["has_category"] else config["arousal"]


@pytest.fixture
def wav(tmp_path):
    sr = 16000
    t = np.arange(3 * sr) / sr
    y = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    path = tmp_path / "test.wav"
    sf.write(path, y.astype(np.float32), sr)
    return str(path)


def test_predict_clip(model, labels, wav):
    out = model.predict_clip(wav)
    assert out["label"] in labels
    assert list(out["probabilities"]) == labels
    assert sum(out["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_timeline(model, labels, wav):
    rows = model.timeline(wav)
    assert [r["start"] for r in rows] == [0.0, 1.0]
    assert all(r["emotion"] in labels for r in rows)


def test_timeline_rows_carry_probabilities(model, labels, wav):
    rows = model.timeline(wav)
    assert all(list(r["probabilities"]) == labels for r in rows)


def test_analyse_reads_once_and_clips_the_last_window(model, labels, wav):
    out = model.analyse(wav, max_sec=300)
    assert out["duration"] == 3.0
    assert out["clip"]["label"] in labels
    assert out["timeline"][-1]["end"] == 3.0
    assert out["moments"] == [m for m in out["moments"] if m["start"] < m["end"]]
    with pytest.raises(ValueError):
        model.analyse(wav, max_sec=1)


def test_api_analyse_and_info(wav):
    from fastapi.testclient import TestClient

    from backend.api import app

    client = TestClient(app)
    info = client.get("/info").json()
    assert info["labels"] and info["max_seconds"] == 300
    with open(wav, "rb") as f:
        r = client.post("/analyse", files={"file": ("clip.wav", f, "audio/wav")})
    assert r.status_code == 200 and r.json()["duration"] == 3.0
    r = client.post("/analyse", files={"file": ("notes.txt", b"not audio", "text/plain")})
    assert r.status_code == 415


@pytest.mark.parametrize("endpoint", ["/analyse", "/predict", "/timeline"])
def test_api_refuses_long_and_large_uploads(tmp_path, monkeypatch, endpoint):
    from fastapi.testclient import TestClient

    from backend import api

    client = TestClient(api.app)
    path = tmp_path / "long.wav"
    sf.write(path, np.zeros(16000 * 3, np.float32), 16000)
    body = path.read_bytes()
    monkeypatch.setattr(api, "MAX_SEC", 2)
    assert client.post(endpoint, files={"file": ("long.wav", body, "audio/wav")}).status_code == 400

    monkeypatch.setattr(api, "MAX_BYTES", 1000)
    monkeypatch.setattr(api, "FORM_BYTES", 1000)
    r = client.post(endpoint, files={"file": ("big.wav", body, "audio/wav")}, headers={"Origin": "https://example.org"})
    assert r.status_code == 413 and "larger" in r.json()["detail"]
    assert r.headers["access-control-allow-origin"] == "*"

    # The same body sent in chunks, so without a Content-Length header.
    form = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n' + body + b"\r\n--x--\r\n"
    chunks = (form[i : i + 500] for i in range(0, len(form), 500))
    r = client.post(endpoint, content=chunks, headers={"Content-Type": "multipart/form-data; boundary=x"})
    assert r.status_code == 413
