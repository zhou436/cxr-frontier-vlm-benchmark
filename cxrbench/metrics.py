"""AUROC, sensitivity at a fixed specificity, box overlap, and their confidence intervals and tests.

Scores are lists with None for an unreadable answer. All random draws use the same seed.
"""
import math
from fractions import Fraction

import numpy as np
from scipy.stats import norm

from .parse import CANVAS

SEED = 20261201
DRAWS = 2000
PERMUTATIONS = 200
MIN_COVERAGE = 0.90
SPECIFICITY = 0.90


def coverage(scores):
    """Share of readable answers."""
    return float(np.mean([s is not None for s in scores])) if len(scores) else 0.0


def auroc(y, s):
    """Mann-Whitney AUROC, a tie counts one half."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def worst_rank(y, scores):
    """Rank unreadable positives below and unreadable negatives above every readable answer."""
    y = np.asarray(y, int)
    s = np.array([np.nan if v is None else float(v) for v in scores])
    lost = np.isnan(s)
    low, high = (0.0, 1.0) if lost.all() else (np.nanmin(s), np.nanmax(s))
    s[lost & (y == 1)] = low - 1
    s[lost & (y == 0)] = high + 1
    return s


def resamples(strata):
    """Bootstrap indices, drawn with replacement within each stratum."""
    rng = np.random.default_rng(SEED)
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == g) for g in sorted(set(strata.tolist()))]
    for _ in range(DRAWS):
        yield np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])


def bootstrap_auroc(y, s, strata):
    """AUROC of every resample. Each stratum lies within one class, so only the image counts change."""
    counts = np.array([np.bincount(i, minlength=len(y)) for i in resamples(strata)])
    pos, neg = s[y == 1], s[y == 0]
    wins = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    return ((counts[:, y == 1] @ wins) * counts[:, y == 0]).sum(1) / wins.size


def interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def auroc_ci(y, scores, strata):
    out = {'n': len(y), 'coverage': coverage(scores)}
    if len(set(y)) < 2 or out['coverage'] < MIN_COVERAGE:
        return {**out, 'evaluable': False}
    y, s = np.asarray(y, int), worst_rank(y, scores)
    lo, hi = interval(bootstrap_auroc(y, s, strata))
    return {**out, 'evaluable': True, 'auroc': auroc(y, s), 'lo': lo, 'hi': hi}


def roc_curve(y, s):
    """False- and true-positive rates. Tied scores form one straight segment."""
    order = np.argsort(-s, kind='mergesort')
    s, y = s[order], np.asarray(y, int)[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, fp = np.cumsum(y)[last], np.cumsum(1 - y)[last]
    return np.r_[0, fp / (len(y) - y.sum())], np.r_[0, tp / y.sum()]


def delong(y, a, b):
    """Difference in AUROC of two models on the same images and its two-sided p-value.
    If the estimated variance is zero, the p-value is 1 for a difference of zero and None otherwise."""
    y = np.asarray(y, int)
    v10, v01 = [], []
    for s in (np.asarray(a, float), np.asarray(b, float)):
        pos, neg = s[y == 1], s[y == 0]
        wins = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])
        v10.append(wins.mean(1))
        v01.append(wins.mean(0))
    diff = v10[0].mean() - v10[1].mean()
    parts = v10[0] - v10[1], v01[0] - v01[1]    # paired differences per positive and per negative image
    if max(np.ptp(d) for d in parts) < 1e-12:   # constant up to rounding: no variance
        return float(diff), 1.0 if abs(diff) < 1e-12 else None
    var = sum(d.var(ddof=1) / len(d) for d in parts)
    return float(diff), float(2 * norm.sf(abs(diff / math.sqrt(var))))


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def auroc_difference(y, a, b, strata):
    """AUROC of a minus AUROC of b with a paired bootstrap interval and the DeLong p-value."""
    if min(coverage(a), coverage(b)) < MIN_COVERAGE or min(sum(y), len(y) - sum(y)) < 2:
        return {'evaluable': False}
    y, a, b = np.asarray(y, int), worst_rank(y, a), worst_rank(y, b)
    lo, hi = interval(bootstrap_auroc(y, a, strata) - bootstrap_auroc(y, b, strata))
    diff, p = delong(y, a, b)
    return {'evaluable': True, 'diff': diff, 'lo': lo, 'hi': hi, 'p': p}


def threshold_at_specificity(negatives):
    """Lowest threshold with at least 90% specificity, and that specificity. An unreadable negative counts as a
    false alarm. An image is positive if its score is above the threshold."""
    v = np.sort([np.inf if s is None else s for s in negatives])
    t = v[np.argmax(np.arange(1, len(v) + 1) / len(v) >= SPECIFICITY)]
    return (float(t), float(np.mean(v <= t))) if np.isfinite(t) else (None, None)


def sensitivity_above(positives, t):
    return float(np.mean([s is not None and s > t for s in positives])) if len(positives) else None


def sensitivity_ci(positives, negatives):
    """Sensitivity at the threshold set on the negatives. The bootstrap sets the threshold again in every draw."""
    out = {'n': len(positives), 'n_negatives': len(negatives),
           'coverage': coverage(positives), 'coverage_negatives': coverage(negatives)}
    t, specificity = threshold_at_specificity(negatives)
    if t is None or min(out['coverage'], out['coverage_negatives']) < MIN_COVERAGE:
        return {**out, 'evaluable': False}
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(DRAWS):
        pos = [positives[k] for k in rng.integers(0, len(positives), len(positives))]
        neg = [negatives[k] for k in rng.integers(0, len(negatives), len(negatives))]
        cut, _ = threshold_at_specificity(neg)
        draws.append(0.0 if cut is None else sensitivity_above(pos, cut))
    lo, hi = interval(draws)
    return {**out, 'evaluable': True, 'sensitivity': sensitivity_above(positives, t), 'lo': lo, 'hi': hi,
            'threshold': t, 'specificity': specificity}


def mean_ci(values):
    values = np.asarray(values, float)
    rng = np.random.default_rng(SEED)
    lo, hi = interval([values[rng.integers(0, len(values), len(values))].mean() for _ in range(DRAWS)])
    return float(values.mean()), lo, hi


def box_mask(boxes):
    """Union of boxes [x0, y0, x1, y1] as a pixel mask."""
    mask = np.zeros((CANVAS, CANVAS), bool)
    for b in boxes:
        x0, y0, x1, y1 = (int(round(min(max(v, 0), CANVAS))) for v in b)
        mask[y0:y1, x0:x1] = True
    return mask


def exact_iou(boxes, reference):
    if not boxes:
        return Fraction(0)
    mask = box_mask(boxes)
    both = int(np.count_nonzero(mask & reference))
    either = int(np.count_nonzero(mask)) + int(np.count_nonzero(reference)) - both
    return Fraction(both, either) if either else Fraction(0)


def iou(boxes, reference):
    """Intersection over union of the merged boxes and the reference mask. No box gives 0."""
    return float(exact_iou(boxes, reference))


def shuffled_boxes(boxes, references, groups):
    """Move the boxes between images of the same group and compare the mean IoU with the original one.
    None if every group has a single image."""
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    members = [m for m in members.values() if len(m) > 1]
    if not members:
        return None
    n = sum(len(m) for m in members)
    cache = {}

    def total(pairs):                           # exact sum, so that rounding neither breaks nor makes a tie
        for j, i in pairs:
            if (j, i) not in cache:
                cache[j, i] = exact_iou(boxes[j], references[i])
        return sum(cache[p] for p in pairs)

    observed = total([(i, i) for m in members for i in m])
    rng = np.random.default_rng(SEED)
    totals = [total([(j, i) for m in members for i, j in zip(m, rng.permutation(m).tolist())])
              for _ in range(PERMUTATIONS)]
    shuffled = float(sum(totals) / (n * PERMUTATIONS))
    return {'observed': float(observed / n), 'shuffled': shuffled, 'diff': float(observed / n) - shuffled,
            'p': (1 + sum(t >= observed for t in totals)) / (PERMUTATIONS + 1)}
