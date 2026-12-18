import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import prepare_dataset as prep  # noqa: E402


def speech_like(seconds, sr=prep.SR, seed=0):
    """Bursts of 1.5 s tone separated by 0.8 s of near silence."""
    rng = np.random.default_rng(seed)
    y = 0.002 * rng.standard_normal(int(seconds * sr))
    t = 0.0
    while t + 1.5 < seconds:
        a, b = int(t * sr), int((t + 1.5) * sr)
        y[a:b] += 0.3 * np.sin(2 * np.pi * 200 * np.arange(b - a) / sr)
        t += 2.3
    return y


def write(path, y, sr=prep.SR):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wavfile.write(path, sr, (y * 32767).astype(np.int16))


def run(*argv):
    prep.main(list(argv))


@pytest.fixture
def raw_by_folder(tmp_path):
    raw = tmp_path / "raw"
    for i, emo in enumerate(["angry", "happy", "sad", "neutral", "surprise"]):
        for k in range(4):
            write(str(raw / emo / f"take{k}.wav"), speech_like(3 if k % 2 else 12, seed=i * 10 + k))
    return raw


def test_labels_from_folders_one_speaker(tmp_path, raw_by_folder):
    out = tmp_path / "out"
    run("clips", "--raw", str(raw_by_folder), "--out", str(out), "--speaker", "friend", "--gender", "m", "--trust-file-labels")
    e = pd.read_csv(out / "egyptian.csv")
    assert set(e.label) == set(prep.FIVE)
    assert set(e.split) == {"train", "dev", "test"}
    assert e.groupby("speaker").split.nunique().max() == 1
    assert (e.real_speaker == "friend").all()
    for p in e.path:
        sr, y = wavfile.read(out / p)
        assert sr == 16000 and y.ndim == 1 and 1.0 <= len(y) / sr <= 6.0
    # every emotion reaches every split
    assert (pd.crosstab(e.split, e.label) > 0).all().all()


def test_rerun_keeps_split(tmp_path, raw_by_folder):
    out = tmp_path / "out"
    run("clips", "--raw", str(raw_by_folder), "--out", str(out), "--speaker", "friend", "--trust-file-labels")
    first = pd.read_csv(out / "egyptian.csv").set_index("path").split
    write(str(raw_by_folder / "happy" / "take9.wav"), speech_like(4, seed=99))
    run("clips", "--raw", str(raw_by_folder), "--out", str(out), "--speaker", "friend", "--seed", "5", "--trust-file-labels")
    second = pd.read_csv(out / "egyptian.csv").set_index("path").split
    assert (second.loc[first.index] == first).all()
    assert len(second) == len(first) + 1


def test_annotation_round_trip(tmp_path):
    raw = tmp_path / "raw"
    for k in range(6):
        write(str(raw / f"s0{k % 3}_f_phone_{k}.wav"), speech_like(3, seed=k), sr=44100)
    out = tmp_path / "out"
    run("clips", "--raw", str(raw), "--out", str(out))
    assert not (out / "egyptian.csv").exists()
    sheet = pd.read_csv(out / "annotation_sheet.csv")
    assert len(sheet) == 6
    sheet["label_1"] = ["angry", "happy", "low", "neutral", "surprised", "angry"]
    sheet["label_2"] = ["Angry", "happy", "sad", "happy", "", "happy"]
    sheet["label_3"] = ["angry", "neutral", "low", "neutral", "", "low"]
    sheet.to_csv(out / "annotation_sheet.csv", index=False)
    run("finalize", "--out", str(out))
    e = pd.read_csv(out / "egyptian.csv", dtype={"speaker": str})
    assert len(e) == 4  # row 5 has one vote, row 6 has no majority
    assert set(e.speaker) <= {"s00", "s01", "s02"}
    assert (e.gender == "f").all() and (e.channel == "phone").all()
    assert len(pd.read_csv(out / "dropped_clips.csv")) == 2


def test_labels_csv(tmp_path):
    raw = tmp_path / "raw"
    names = ["a.wav", "b.wav", "c.wav"]
    for k, n in enumerate(names):
        write(str(raw / n), speech_like(3, seed=k))
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"file": names, "label": ["angry", "فرحان", "tired"]}).to_csv(labels, index=False)
    out = tmp_path / "out"
    run("clips", "--raw", str(raw), "--out", str(out), "--labels", str(labels), "--speaker", "x", "--trust-file-labels")
    e = pd.read_csv(out / "egyptian.csv")
    assert sorted(e.label) == ["angry", "happy", "low"]


def test_duplicate_files_are_skipped(tmp_path):
    raw = tmp_path / "raw"
    y = speech_like(3, seed=1)
    write(str(raw / "a" / "happy_1.wav"), y)
    write(str(raw / "b" / "happy_copy.wav"), y)
    write(str(raw / "b" / "angry_2.wav"), speech_like(3, seed=2))
    out = tmp_path / "out"
    run("clips", "--raw", str(raw), "--out", str(out), "--speaker", "x")
    assert len(pd.read_csv(out / "clips.csv")) == 2


def three_speakers(tmp_path, n=9, prefix=""):
    raw = tmp_path / "raw"
    emotions = ["angry", "happy", "sad"]
    for k in range(n):
        write(str(raw / f"s0{k % 3}_f_phone_{prefix}{emotions[k % 3]}_{k}.wav"), speech_like(3, seed=k))
    return raw


def test_dev_and_test_labels_come_from_annotators(tmp_path):
    raw = three_speakers(tmp_path)
    out = tmp_path / "out"
    run("clips", "--raw", str(raw), "--out", str(out))
    clips = pd.read_csv(out / "clips.csv")
    sheet = pd.read_csv(out / "annotation_sheet.csv")
    held = clips[clips.split.isin(["dev", "test"])]
    assert len(held) and set(held.path) == set(sheet.path)
    assert clips[clips.split == "train"].file_label.notna().all()
    assert held.name_label.notna().all() and held.file_label.isna().all()


def test_nobody_labels_their_own_clips(tmp_path):
    raw = three_speakers(tmp_path)
    out = tmp_path / "out"
    run("clips", "--raw", str(raw), "--out", str(out), "--collector", "Ali", "--annotators", "ali", "khaled", "hatem", "mazen")
    sheet = pd.read_csv(out / "annotation_sheet.csv", dtype=str, keep_default_na=False)
    assert [c for c in sheet.columns if c.startswith("label_")] == ["label_ali", "label_khaled", "label_hatem", "label_mazen"]
    assert (sheet.label_ali == "-").all() and (sheet.label_khaled == "").all()
    # Ali votes on his own clips anyway, against the other three: his votes must not count.
    sheet["label_ali"] = "surprised"
    sheet["label_khaled"] = "angry"
    sheet["label_hatem"] = "angry"
    sheet["label_mazen"] = ["angry", "happy"] * (len(sheet) // 2) + ["angry"] * (len(sheet) % 2)
    sheet["label_auto-emotion2vec"] = "neutral"
    sheet.to_csv(out / "annotation_sheet.csv", index=False)
    run("finalize", "--out", str(out))
    e = pd.read_csv(out / "egyptian.csv")
    held = e[e.split.isin(["dev", "test"])]
    assert len(held) == len(sheet) and (held.label == "angry").all()
    summary = __import__("json").load(open(out / "summary.json"))
    assert summary["kappa_clips"] == len(sheet)


def test_lock_freezes_the_test_set(tmp_path):
    raw = three_speakers(tmp_path)
    out = tmp_path / "out"
    run("clips", "--raw", str(raw), "--out", str(out))
    sheet = pd.read_csv(out / "annotation_sheet.csv", dtype=str, keep_default_na=False)
    for c in ["label_1", "label_2", "label_3"]:
        sheet[c] = "happy"
    sheet.to_csv(out / "annotation_sheet.csv", index=False)
    run("finalize", "--out", str(out))
    run("lock", "--out", str(out))
    with pytest.raises(SystemExit) as again:
        run("lock", "--out", str(out))
    assert "already exists" in str(again.value)
    with pytest.raises(SystemExit) as ok:
        run("lock", "--out", str(out), "--check")
    assert ok.value.code == 0
    # Relabelling a test clip after the lock is refused.
    test_paths = set(pd.read_csv(out / "egyptian.csv").query("split == 'test'").path)
    sheet.loc[sheet.path.isin(test_paths), "label_1"] = "angry"
    sheet.loc[sheet.path.isin(test_paths), "label_2"] = "angry"
    sheet.to_csv(out / "annotation_sheet.csv", index=False)
    with pytest.raises(SystemExit) as refused:
        run("finalize", "--out", str(out))
    assert "locked" in str(refused.value)
    # Changed audio is caught by --check.
    first = sorted(test_paths)[0]
    write(str(out / first), speech_like(2, seed=123))
    with pytest.raises(SystemExit) as changed:
        run("lock", "--out", str(out), "--check")
    assert changed.value.code == 1


def test_label_studio_round_trip(tmp_path):
    import json

    raw = three_speakers(tmp_path)
    out = tmp_path / "out"
    run("clips", "--raw", str(raw), "--out", str(out), "--collector", "ali", "--annotators", "ali", "khaled", "hatem", "mazen")
    config = (out / "label_studio" / "config.xml").read_text(encoding="utf-8")
    assert all(f'<Choice value="{f}"/>' in config for f in prep.FIVE)
    tasks = json.load(open(out / "label_studio" / "tasks.json", encoding="utf-8"))
    sheet = pd.read_csv(out / "annotation_sheet.csv", dtype=str, keep_default_na=False)
    assert [t["data"]["path"] for t in tasks] == sheet.path.tolist()
    assert all(t["data"]["audio"].endswith(t["data"]["path"]) and t["data"]["collector"] == "ali" for t in tasks)

    def ann(user, choice):
        return {"completed_by": user, "result": [{"from_name": "emotion", "to_name": "audio", "type": "choices", "value": {"choices": [choice]}}]}

    export = [{"data": t["data"], "annotations": [ann(2, "Angry"), ann({"id": 3, "email": "hatem@team.eg"}, "angry"),
                                                   ann(4, "happy"), {"was_cancelled": True, "completed_by": 1, "result": []}]}
              for t in tasks]
    export.append({"data": {"path": "clips/not_in_sheet.wav"}, "annotations": [ann(2, "angry")]})
    json.dump(export, open(tmp_path / "export.json", "w", encoding="utf-8"))
    run("import-ls", "--export", str(tmp_path / "export.json"), "--out", str(out), "--users", "2=khaled", "4=Mazen")
    sheet = pd.read_csv(out / "annotation_sheet.csv", dtype=str, keep_default_na=False)
    assert (sheet.label_khaled == "angry").all() and (sheet.label_hatem == "angry").all() and (sheet.label_mazen == "happy").all()
    assert (sheet.label_ali == "-").all()
    run("finalize", "--out", str(out))
    e = pd.read_csv(out / "egyptian.csv")
    assert (e[e.split.isin(["dev", "test"])].label == "angry").all()


def test_release_holds_labels_and_lock_without_names(tmp_path):
    raw = three_speakers(tmp_path)
    out, to = tmp_path / "out", tmp_path / "release"
    run("clips", "--raw", str(raw), "--out", str(out))
    sheet = pd.read_csv(out / "annotation_sheet.csv", dtype=str, keep_default_na=False)
    for c in ["label_1", "label_2", "label_3"]:
        sheet[c] = "happy"
    sheet.to_csv(out / "annotation_sheet.csv", index=False)
    run("finalize", "--out", str(out))
    run("lock", "--out", str(out))
    run("release", "--out", str(out), "--to", str(to))
    e = pd.read_csv(out / "egyptian.csv", dtype={"real_speaker": str})
    released = pd.read_csv(to / "labels.csv")
    assert len(released) == len(e) and released.speaker.nunique() == e.real_speaker.nunique()
    text = (to / "labels.csv").read_text() + (to / "test_lock.json").read_text()
    assert not any(name in text for name in e.real_speaker.unique()) and "clips/" not in text
    lock = __import__("json").load(open(to / "test_lock.json"))
    assert len(lock["entries"]) == (e.split == "test").sum()

