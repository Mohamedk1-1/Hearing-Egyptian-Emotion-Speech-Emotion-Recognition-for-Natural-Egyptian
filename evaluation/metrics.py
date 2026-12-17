"""Metrics used in the report. Plain numpy, so they give the same numbers everywhere."""

import numpy as np


def confusion(y, p, k):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (np.asarray(y, int), np.asarray(p, int)), 1)
    return m


def recalls(y, p, k):
    m = confusion(y, p, k)
    support = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.diag(m) / support
    return r, support


def uar(y, p, k):
    """Unweighted average recall over the classes that appear in y."""
    r, support = recalls(y, p, k)
    return float(np.nanmean(r[support > 0])) if (support > 0).any() else float("nan")


def macro_f1(y, p, k):
    m = confusion(y, p, k)
    present = m.sum(1) > 0
    tp = np.diag(m).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(m.sum(0) > 0, tp / m.sum(0), 0.0)
        recall = np.where(m.sum(1) > 0, tp / m.sum(1), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return float(f1[present].mean()) if present.any() else float("nan")


def accuracy(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p))) if len(y) else float("nan")


def bootstrap_ci(y, p, k, fn=uar, n=1000, seed=0, groups=None):
    """95% percentile bootstrap CI. With groups, whole groups (recordings or speakers) are resampled."""
    y, p = np.asarray(y), np.asarray(p)
    if len(y) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    if groups is None:
        draws = (rng.integers(0, len(y), len(y)) for _ in range(n))
    else:
        groups = np.asarray(groups)
        members = [np.where(groups == g)[0] for g in np.unique(groups)]
        draws = (np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(n))
    scores = np.array([fn(y[i], p[i], k) for i in draws])
    scores = scores[~np.isnan(scores)]
    if not len(scores):
        return float("nan"), float("nan")
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
