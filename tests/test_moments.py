import pandas as pd

from backend.inference import egyptian_test_score, merge_highlights, merge_moments


def row(start, conf, flag):
    return {"start": float(start), "end": float(start + 2), "confidence": conf, "flag": flag}


def test_overlapping_flagged_windows_become_one_moment():
    rows = [row(0, 0.6, True), row(1, 0.9, True), row(2, 0.5, False), row(3, 0.4, False), row(6, 0.7, True)]
    assert merge_moments(rows) == [{"start": 0.0, "end": 3.0, "peak": 0.9}, {"start": 6.0, "end": 8.0, "peak": 0.7}]


def test_no_flag_no_moment():
    assert merge_moments([row(0, 0.9, False), row(1, 0.8, False)]) == []


def test_highlights_cover_the_other_emotions_without_overlap():
    def r(start, emotion, conf=0.8, flag=False):
        return {"start": float(start), "end": float(start + 2), "emotion": emotion, "confidence": conf, "flag": flag}

    rows = [r(0, "low", 0.6), r(1, "low", 0.9), r(2, "happy"), r(3, "neutral"), r(4, "surprised", 0.4), r(5, "angry", flag=True)]
    assert merge_highlights(rows) == [
        {"start": 0.0, "end": 2.0, "peak": 0.9, "emotion": "low"},
        {"start": 2.0, "end": 4.0, "peak": 0.8, "emotion": "happy"},
    ]


def test_score_prefers_the_single_saved_model_and_skips_baselines(tmp_path):
    pd.DataFrame([
        {"system": "B2 emotion2vec+ zero shot", "split": "test_egypt", "five_uar": 1.0, "five_ci": "1.000 to 1.000"},
        {"system": "P3 ensemble", "split": "test_egypt", "five_uar": 0.40, "five_ci": "0.345 to 0.614"},
        {"system": "P3 single model", "split": "test_egypt", "five_uar": 0.39, "five_ci": "0.312 to 0.614"},
        {"system": "P3 single model", "split": "dev_egypt", "five_uar": 0.50, "five_ci": "0.3 to 0.6"},
    ]).to_csv(tmp_path / "results.csv", index=False)
    assert egyptian_test_score(str(tmp_path)) == {"system": "P3 single model", "five_uar": 0.39, "ci": [0.312, 0.614], "chance": 0.2}


def test_score_is_none_without_results(tmp_path):
    assert egyptian_test_score(str(tmp_path)) is None
