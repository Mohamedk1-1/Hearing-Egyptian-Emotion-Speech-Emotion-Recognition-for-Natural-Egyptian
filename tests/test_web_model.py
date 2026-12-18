"""The browser model (scripts/export_web_model.py) must give the same answers as the backend."""

import json

import numpy as np
import pytest

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


def test_exported_model_matches_the_backend(fake_bundle, tmp_path):
    from backend.inference import EmotionModel
    from scripts.export_web_model import export_onnx, quantise, write_parts

    model = EmotionModel(fake_bundle, device="cpu")
    rng = np.random.default_rng(0)
    waves = [rng.standard_normal(n).astype(np.float32) for n in (1600, 20000, 32000, 64000)]
    want = model.probs([(w, len(w)) for w in waves], batch=1)

    full, small = str(tmp_path / "full.onnx"), str(tmp_path / "small.onnx")
    export_onnx(model.net, full)
    quantise(full, small, 8)
    session = ort.InferenceSession(small, providers=["CPUExecutionProvider"])
    for i, w in enumerate(waves):
        x = ((w - w.mean()) / (w.std() + 1e-7))[None]
        for got, expected in zip(session.run(None, {"x": x}), want):
            assert got[0] == pytest.approx(expected[i], abs=0.05)

    manifest = write_parts(small, model, str(tmp_path / "web"))
    joined = b"".join((tmp_path / "web" / p).read_bytes() for p in manifest["parts"])
    assert joined == open(small, "rb").read()
    assert json.load(open(tmp_path / "web" / "manifest.json"))["info"]["labels"] == model.labels
