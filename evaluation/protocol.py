"""The evaluation protocol from the proposal (sections 4 to 6), in plain numpy.

- `success_rule`: the success test (section 5). The system must beat emotion2vec+ (B2) by at
  least 5 UAR points and the two 95% bootstrap intervals must not overlap.
- `paired_bootstrap`: a second look at the same comparison, not the success test. Resample test
  speakers with replacement 1,000 times and report the 95% interval of the UAR difference.
- `loso_weight`: the one parameter P2 tunes on the Egyptian dev set, the fusion weight, picked
  from 11 values between 0 and 1 by leave-one-speaker-out over the dev speakers.
- `loco_folds`: leave-one-call-out folds for ANAD (8 calls, 8 folds).

The Kaggle notebooks have no checkout of this repository, so they hold a copy of these
functions. Keep the two in step.
"""

import numpy as np

from evaluation.metrics import uar

FUSION_WEIGHTS = [round(float(w), 1) for w in np.linspace(0, 1, 11)]
SUCCESS_MARGIN = 0.05  # UAR over B2


def _members(groups):
    groups = np.asarray(groups)
    return [np.where(groups == g)[0] for g in np.unique(groups)]


def success_rule(uar_a, ci_a, uar_b, ci_b, margin=SUCCESS_MARGIN):
    """(gain, intervals apart, success) of system a over baseline b; each ci is (low, high)."""
    gain = float(uar_a - uar_b)
    apart = bool(ci_a[0] > ci_b[1])
    return gain, apart, bool(gain >= margin - 1e-9 and apart)


def paired_bootstrap(y, pred_a, pred_b, groups, k, fn=uar, n=1000, seed=0):
    """fn(a) - fn(b), with a 95% interval from resampling whole groups (speakers) for both systems at once.

    Returns (difference, lo, hi). Both systems are scored on the same resample every time, which is
    what makes the test paired.
    """
    y, a, b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    if len(y) == 0:
        return float("nan"), float("nan"), float("nan")
    members = _members(groups)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        diffs.append(fn(y[i], a[i], k) - fn(y[i], b[i], k))
    diffs = np.array(diffs)
    diffs = diffs[~np.isnan(diffs)]
    diff = fn(y, a, k) - fn(y, b, k)
    if not len(diffs):
        return float(diff), float("nan"), float("nan")
    return float(diff), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def loso_weight(y, predict, groups, k, weights=FUSION_WEIGHTS, fn=uar):
    """Pick one weight by leave-one-speaker-out, so no single speaker decides it.

    predict(w, idx) returns the predicted labels of the clips idx with weight w.
    For each speaker, the weight that scores best on the other speakers is that fold's pick
    (ties go to the smaller weight). The final weight is the median pick, rounded down to a
    value in `weights`. The held-out score scores each speaker with the weight picked without
    them, which is an honest estimate of how the tuned system does on new speakers.

    Returns {"weight", "picks", "held_out", "curve"}; curve is fn on all clips for every weight.
    """
    y = np.asarray(y)
    weights = sorted(weights)
    everything = np.arange(len(y))
    curve = {w: fn(y, predict(w, everything), k) for w in weights}
    members = _members(groups)
    if len(members) < 2:
        best = max(weights, key=lambda w: (curve[w], -w))
        return {"weight": best, "picks": [best], "held_out": float("nan"), "curve": curve}
    picks, held_pred = [], np.zeros(len(y), dtype=int)
    for out in members:
        rest = np.setdiff1d(everything, out)
        scores = {w: fn(y[rest], predict(w, rest), k) for w in weights}
        pick = max(weights, key=lambda w: (np.nan_to_num(scores[w], nan=-1.0), -w))
        picks.append(pick)
        held_pred[out] = predict(pick, out)
    ordered = sorted(picks)
    weight = ordered[(len(ordered) - 1) // 2]
    return {"weight": weight, "picks": picks, "held_out": fn(y, held_pred, k), "curve": curve}


def loco_folds(groups):
    """(held-out group, train indices, held-out indices) for every group, in sorted order."""
    groups = np.asarray(groups)
    everything = np.arange(len(groups))
    for g in np.unique(groups):
        held = np.where(groups == g)[0]
        yield g, np.setdiff1d(everything, held), held
