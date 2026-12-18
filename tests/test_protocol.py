import numpy as np
import pytest

from evaluation.metrics import uar
from evaluation.protocol import FUSION_WEIGHTS, loco_folds, loso_weight, paired_bootstrap, success_rule


def test_fusion_grid_is_eleven_values_from_0_to_1():
    assert FUSION_WEIGHTS == [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def speakers(n_speakers=8, per=10):
    return np.repeat(np.arange(n_speakers), per)


def test_success_needs_five_points_and_intervals_that_do_not_overlap():
    assert success_rule(0.60, (0.55, 0.65), 0.50, (0.45, 0.54))[2]
    assert not success_rule(0.54, (0.53, 0.55), 0.50, (0.49, 0.51))[2]  # only 4 points
    assert not success_rule(0.60, (0.50, 0.70), 0.50, (0.40, 0.55))[2]  # intervals overlap
    assert not success_rule(0.40, (0.35, 0.45), 1.00, (1.00, 1.00))[2]  # worse than the baseline


def test_paired_bootstrap_detects_a_clear_gain():
    g = speakers()
    y = np.tile([0, 1, 2, 3, 4], len(g) // 5)
    good = y.copy()
    bad = np.where(np.arange(len(y)) % 2 == 0, y, (y + 1) % 5)
    diff, lo, hi = paired_bootstrap(y, good, bad, g, 5, n=300)
    assert diff == pytest.approx(uar(y, good, 5) - uar(y, bad, 5))
    assert 0 < lo <= diff <= hi


def test_paired_bootstrap_same_system_is_zero():
    g = speakers()
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, len(g))
    p = rng.integers(0, 5, len(g))
    diff, lo, hi = paired_bootstrap(y, p, p, g, 5, n=200)
    assert diff == lo == hi == 0


def test_paired_bootstrap_resamples_whole_speakers():
    # Speakers of different sizes: resampling clips always draws len(y) clips,
    # resampling whole speakers draws a different total almost every time.
    g = np.repeat(np.arange(4), [5, 10, 20, 40])
    y = np.tile([0, 1, 2, 3, 4], len(g) // 5)
    sizes = []

    def spy(yy, pp, k):
        sizes.append(len(yy))
        return uar(yy, pp, k)

    paired_bootstrap(y, y, (y + 1) % 5, g, 5, fn=spy, n=50)
    assert len(set(sizes)) > 3
    assert all(s % 5 == 0 for s in sizes)


def test_paired_bootstrap_is_reproducible():
    g = speakers()
    rng = np.random.default_rng(1)
    y, a, b = rng.integers(0, 5, (3, len(g)))
    assert paired_bootstrap(y, a, b, g, 5, n=100) == paired_bootstrap(y, a, b, g, 5, n=100)


def test_loso_weight_picks_the_weight_that_helps_every_speaker():
    g = speakers(6, 10)
    y = np.tile([0, 1], len(g) // 2)
    acoustic = np.zeros(len(y), int)  # always class 0

    def predict(w, idx):
        return np.where(w >= 0.6, y[idx], acoustic[idx])  # text fixes everything from 0.6 up

    out = loso_weight(y, predict, g, 2)
    assert out["weight"] == 0.6
    assert out["picks"] == [0.6] * 6
    assert out["held_out"] == pytest.approx(1.0)
    assert set(out["curve"]) == set(FUSION_WEIGHTS)


def test_loso_weight_one_speaker_cannot_decide():
    # Speaker 0 is helped by weight 1.0, everyone else is best at 0.
    g = speakers(5, 10)
    y = np.tile([0, 1], len(g) // 2)
    good_at_zero = y.copy()

    def predict(w, idx):
        p = np.where(w == 0, good_at_zero[idx], 1 - y[idx])
        p = np.where((g[idx] == 0) & (w == 1.0), y[idx], p)
        p = np.where((g[idx] == 0) & (w != 1.0), 1 - y[idx], p)
        return p

    out = loso_weight(y, predict, g, 2)
    assert out["weight"] == 0.0


def test_loso_weight_single_speaker_falls_back():
    y = np.array([0, 1, 0, 1])
    out = loso_weight(y, lambda w, idx: y[idx] if w == 0.3 else 1 - y[idx], np.zeros(4), 2)
    assert out["weight"] == 0.3 and np.isnan(out["held_out"])


def test_loco_folds_cover_every_call_once():
    calls = np.array(["v1", "v2", "v1", "v3", "v2", "v3"])
    folds = list(loco_folds(calls))
    assert [f[0] for f in folds] == ["v1", "v2", "v3"]
    held = np.concatenate([f[2] for f in folds])
    assert sorted(held) == list(range(6))
    for call, train, out in folds:
        assert set(calls[out]) == {call} and call not in set(calls[train])
