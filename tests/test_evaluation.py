import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from evaluation.metrics import bootstrap_ci, macro_f1, uar


def test_uar_ignores_absent_classes():
    assert uar([0, 0, 1, 1], [0, 0, 1, 0], 5) == pytest.approx(0.75)
    assert macro_f1([0, 1], [0, 1], 3) == pytest.approx(1.0)


def test_bootstrap_is_reproducible():
    y = np.array([0, 1, 2] * 10)
    p = np.array([0, 1, 1] * 10)
    assert bootstrap_ci(y, p, 3, n=200) == bootstrap_ci(y, p, 3, n=200)


def test_padding_is_masked(fake_bundle):
    from backend.inference import EmotionModel

    m = EmotionModel(fake_bundle, device="cpu")
    w = np.random.default_rng(1).standard_normal(16000).astype(np.float32)
    short_a, short_c = m.probs([(w, len(w))])
    padded_a, padded_c = m.probs([(w, len(w)), m.fix(np.ones(64000, np.float32))])
    np.testing.assert_allclose(short_a[0], padded_a[0], atol=1e-4)
    np.testing.assert_allclose(short_c[0], padded_c[0], atol=1e-4)


def test_whole_clip_covers_long_recordings(fake_bundle, tmp_path):
    from backend.inference import EmotionModel

    m = EmotionModel(fake_bundle, device="cpu")
    path = tmp_path / "long.wav"
    sf.write(path, 0.1 * np.random.default_rng(2).standard_normal(16000 * 11).astype(np.float32), 16000)
    out = m.predict_clip(str(path))
    assert out["seconds_scored"] == pytest.approx(11, abs=0.01)
    assert len(m.windows(m.load_audio(str(path)))) == 5
    assert sum(out["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_evaluation_end_to_end(fake_bundle, fake_test_data, tmp_path, capsys):
    from evaluation.__main__ import main

    out = tmp_path / "out"
    assert main(["--bundle", fake_bundle, "--data", fake_test_data, "--out", str(out), "--bootstrap", "50"]) == 0
    text = capsys.readouterr().out
    for part in ["1. Metrics on the test data", "2. Training curves", "3. Error analysis", "egyptian / five", "baved / arousal", "anad / category",
                 "By subset", "telephone = telephone", "telephone = not telephone", "origin = youtube", "of whole recordings / speakers",
                 "Success test: at least +0.05 UAR over B2", "UAR gain over B2", "4 speakers", "Egyptian test set lock: unknown"]:
        assert part in text
    for f in ["metrics.csv", "predictions.csv", "training_curves.png", "confusion_egyptian_five.png", "subsets.csv", "success_test.csv"]:
        assert (out / f).exists()
    m = pd.read_csv(out / "metrics.csv").set_index("test set")
    assert 0 <= m.loc["egyptian / five", "angry recall"] <= 1
    first = pd.read_csv(out / "metrics.csv")
    main(["--bundle", fake_bundle, "--data", fake_test_data, "--out", str(out), "--bootstrap", "50"])
    pd.testing.assert_frame_equal(first, pd.read_csv(out / "metrics.csv"))


def test_cap_per_set_is_stratified(fake_bundle, fake_test_data):
    import json

    from evaluation.__main__ import load_tests

    config = json.load(open(os.path.join(fake_bundle, "config.json")))
    df, total = load_tests(fake_test_data, config, 5)
    egy = df[df.source == "egyptian"]
    assert total == 30 and len(egy) == 5 and egy.label.nunique() == 5


def test_timeline_flags_angry_windows(fake_bundle, tmp_path):
    from backend.inference import EmotionModel

    m = EmotionModel(fake_bundle, device="cpu")
    path = tmp_path / "call.wav"
    sf.write(path, 0.1 * np.random.default_rng(3).standard_normal(16000 * 7).astype(np.float32), 16000)
    rows = m.timeline(str(path))
    assert len(rows) == 6
    assert all(r["flag"] == (r["emotion"] == "angry") for r in rows)


def test_success_test_needs_a_gain_and_separate_intervals():
    from evaluation.__main__ import success_test

    config = {"five": ["neutral", "low", "angry", "happy", "surprised"], "arousal": ["low", "neutral", "high"], "category": ["angry", "happy", "surprised"]}
    labels = config["five"] * 8
    preds = pd.DataFrame({"set": "egyptian / five", "task": "five", "label": labels, "pred": labels,
                          "b2": [config["five"][(i + 1) % 5] if i % 4 else l for i, l in enumerate(labels)],
                          "speaker": [f"s{i % 6}" for i in range(len(labels))]})
    t = success_test(preds, config, 200).iloc[0]
    assert t["resampled"] == "6 speakers" and t["UAR gain over B2"] > 0.5 and t["intervals apart"] and t["success"]
    same = success_test(preds.assign(b2=preds.pred), config, 200).iloc[0]
    assert same["UAR gain over B2"] == 0 and not same["success"]


def test_build_test_data_uses_the_locked_test_split(tmp_path):
    import importlib

    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    tone = 0.3 * np.sin(2 * np.pi * 200 * np.arange(16000) / 16000)
    for k in range(9):
        y = 0.001 * rng.standard_normal(16000 * 3)
        y[:16000] += tone
        y[24000:40000] += tone
        sf.write(str(raw / f"s0{k % 3}_f_phone_{['angry', 'happy', 'sad'][k % 3]}_{k}.wav"), y.astype(np.float32), 16000)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    prep = importlib.import_module("prepare_dataset")
    build = importlib.import_module("build_test_data")
    out = tmp_path / "egy"
    prep.main(["clips", "--raw", str(raw), "--out", str(out), "--trust-file-labels"])
    e = pd.read_csv(out / "egyptian.csv")
    build.main(["--egyptian", str(out), "--out", str(tmp_path / "td")])
    td = pd.read_csv(tmp_path / "td" / "test.csv")
    assert len(td) == (e.split == "test").sum() > 0
    assert "not locked" in json.load(open(tmp_path / "td" / "lock.json"))["status"]
    prep.main(["lock", "--out", str(out)])
    build.main(["--egyptian", str(out), "--out", str(tmp_path / "td")])
    assert json.load(open(tmp_path / "td" / "lock.json"))["locked"] is True
    build.main(["--egyptian", str(out), "--out", str(tmp_path / "td"), "--egyptian-splits", "train", "dev", "test"])
    assert len(pd.read_csv(tmp_path / "td" / "test.csv")) == len(e)
    assert json.load(open(tmp_path / "td" / "lock.json"))["locked"] is False

    # A Kaggle export renames the Egyptian test clips; --egyptian checks them against the local lock.
    kag = tmp_path / "kaggle"
    (kag / "clips").mkdir(parents=True)
    test = e[e.split == "test"].reset_index(drop=True)
    rows = []
    for n, r in test.iterrows():
        name = f"egyptian_{n:05d}_{os.path.basename(r.path)}"
        shutil.copy(out / r.path, kag / "clips" / name)
        rows.append({"path": f"clips/{name}", "source": "egyptian", "task": "five", "label": r.label, "speaker": r.speaker})
    pd.DataFrame(rows).to_csv(kag / "test.csv", index=False)
    build.main(["--kaggle", str(kag), "--egyptian", str(out), "--out", str(tmp_path / "td")])
    td = pd.read_csv(tmp_path / "td" / "test.csv")
    assert not td.path.str.contains("\\", regex=False).any()
    assert json.load(open(tmp_path / "td" / "lock.json"))["locked"] is True
    rows[0]["label"] = "angry" if rows[0]["label"] != "angry" else "happy"
    pd.DataFrame(rows).to_csv(kag / "test.csv", index=False)
    build.main(["--kaggle", str(kag), "--egyptian", str(out), "--out", str(tmp_path / "td")])
    assert json.load(open(tmp_path / "td" / "lock.json"))["locked"] is False
