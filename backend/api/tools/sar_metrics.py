# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy ranking validation metrics for labeled SAR sets.

Mirrors the exact formulations validated in ``benchmarks/paralog/scoring.py``:
- Mann-Whitney ROC-AUC with averaged ties
- Class-stratified percentile bootstrap 95% confidence interval (``beats_chance``, ``inverted``)
- Truchon & Bayly BEDROC (``alpha = 20.0``, weighting the top ~8% of the ranked list)
- Early Enrichment Factor (EF@1% and EF@5%, paired with top-N sample counts)
- Precision@k and Spearman rank correlation against continuous pActivity/selectivity
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_ALPHA = 0.05
BEDROC_ALPHA = 20.0
MIN_SCORABLE_FOR_AUC = 6


def ranks(values: Sequence[float]) -> np.ndarray:
    """Ascending 1-based ranks with ties averaged."""
    array = np.asarray(values, dtype=float)
    order = np.argsort(array, kind="mergesort")
    out = np.empty(array.shape[0], dtype=float)
    out[order] = np.arange(1, array.shape[0] + 1, dtype=float)

    sorted_values = array[order]
    start = 0
    while start < sorted_values.shape[0]:
        stop = start
        while (
            stop + 1 < sorted_values.shape[0]
            and sorted_values[stop + 1] == sorted_values[start]
        ):
            stop += 1
        if stop > start:
            out[order[start : stop + 1]] = (start + stop + 2) / 2.0
        start = stop + 1
    return out


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape[0] < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    if denom == 0.0:
        return float("nan")
    return float((x * y).sum() / denom)


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation with averaged ties."""
    if len(a) < 2:
        return float("nan")
    return pearson(ranks(a), ranks(b))


def roc_auc(predicted: Sequence[float], positive: Sequence[bool]) -> float:
    """Mann-Whitney ROC-AUC (higher ``predicted`` = more likely positive)."""
    labels = np.asarray(positive, dtype=bool)
    scores = np.asarray(predicted, dtype=float)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    r = ranks(scores)
    total = float(r[labels].sum())
    return (total - positives * (positives + 1) / 2.0) / (positives * negatives)


def auc_interval(
    predicted: Sequence[float],
    positive: Sequence[bool],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = BOOTSTRAP_ALPHA,
    seed: int = 0,
) -> tuple[float, float]:
    """Class-stratified percentile bootstrap CI for ``roc_auc``."""
    labels = np.asarray(positive, dtype=bool)
    scores = np.asarray(predicted, dtype=float)
    pos_index = np.flatnonzero(labels)
    neg_index = np.flatnonzero(~labels)
    if pos_index.size == 0 or neg_index.size == 0:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=float)
    for i in range(resamples):
        take = np.concatenate(
            (
                rng.choice(pos_index, pos_index.size, replace=True),
                rng.choice(neg_index, neg_index.size, replace=True),
            )
        )
        draws[i] = roc_auc(scores[take], labels[take])
    low, high = np.nanpercentile(
        draws, [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )
    return (float(low), float(high))


def precision_at_k(
    predicted: Sequence[float], positive: Sequence[bool], k: int
) -> float:
    labels = np.asarray(positive, dtype=bool)
    scores = np.asarray(predicted, dtype=float)
    if labels.shape[0] == 0:
        return float("nan")
    k_clamped = max(1, min(int(k), labels.shape[0]))
    top = np.argsort(-scores, kind="mergesort")[:k_clamped]
    return float(labels[top].sum()) / k_clamped


def enrichment_factor(
    predicted: Sequence[float],
    positive: Sequence[bool],
    fraction: float = 0.05,
) -> tuple[float, int]:
    """Enrichment factor in the top ``fraction`` of ``predicted`` (with sample count)."""
    labels = np.asarray(positive, dtype=bool)
    scores = np.asarray(predicted, dtype=float)
    total = labels.shape[0]
    actives = int(labels.sum())
    if not total or not actives:
        return float("nan"), 0
    n = max(1, int(round(fraction * total)))
    top = np.argsort(-scores, kind="mergesort")[:n]
    hit_rate = float(labels[top].sum()) / n
    base_rate = actives / total
    return float(hit_rate / base_rate), n


def bedroc(
    predicted: Sequence[float],
    positive: Sequence[bool],
    alpha: float = BEDROC_ALPHA,
) -> float:
    """Truchon & Bayly BEDROC early-recognition score in [0, 1]."""
    labels = np.asarray(positive, dtype=bool)
    scores = np.asarray(predicted, dtype=float)
    total = labels.shape[0]
    actives = int(labels.sum())
    if total < 2 or not actives or actives == total:
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")
    active_ranks = np.flatnonzero(labels[order]) + 1
    ratio = actives / total

    denom_term = math.exp(alpha / total) - 1.0
    if denom_term == 0.0:
        return float("nan")
    total_sum = float(np.sum(np.exp(-alpha * active_ranks / total)))
    random_sum = ratio * (1.0 - math.exp(-alpha)) / denom_term
    if random_sum == 0.0:
        return float("nan")
    cosh_diff = math.cosh(alpha / 2.0) - math.cosh(alpha / 2.0 - alpha * ratio)
    if cosh_diff == 0.0:
        return float("nan")
    factor = ratio * math.sinh(alpha / 2.0) / cosh_diff
    exp_term = 1.0 - math.exp(alpha * (1.0 - ratio))
    if exp_term == 0.0:
        return float("nan")
    offset = 1.0 / exp_term
    return float(total_sum / random_sum * factor + offset)


def _clean_float(val: float, digits: int = 4) -> Optional[float]:
    if math.isnan(val) or math.isinf(val):
        return None
    return round(float(val), digits)


def evaluate_ranking(
    predicted: Sequence[float],
    positive: Sequence[bool],
    *,
    continuous_targets: Optional[Sequence[Optional[float]]] = None,
    min_scorable: int = MIN_SCORABLE_FOR_AUC,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate how well higher ``predicted`` scores enrich for ``positive`` actives."""
    n = len(predicted)
    n_pos = sum(1 for p in positive if p)
    n_neg = n - n_pos
    if n == 0 or n_pos == 0 or n_neg == 0:
        return {
            "scored": n,
            "positives": n_pos,
            "negatives": n_neg,
            "roc_auc": None,
            "auc_ci_low": None,
            "auc_ci_high": None,
            "beats_chance": False,
            "inverted": False,
            "bedroc_20": None,
            "ef_1pct": None,
            "ef_1pct_n": 0,
            "ef_5pct": None,
            "ef_5pct_n": 0,
            "precision_at_k": None,
            "k": 0,
            "spearman_rho": None,
            "spearman_n": 0,
            "warning": "need both active and inactive compounds to compute enrichment metrics",
        }

    k = max(1, round(0.10 * n))
    prec_k = precision_at_k(predicted, positive, k)
    ef1, ef1_n = enrichment_factor(predicted, positive, fraction=0.01)
    ef5, ef5_n = enrichment_factor(predicted, positive, fraction=0.05)
    bed = bedroc(predicted, positive, alpha=BEDROC_ALPHA)

    too_small = n < min_scorable
    if too_small:
        auc_val = float("nan")
        low, high = float("nan"), float("nan")
        warning: Optional[str] = (
            f"only {n} labeled compounds (< {min_scorable}); ROC-AUC omitted to avoid small-sample illusion"
        )
    else:
        auc_val = roc_auc(predicted, positive)
        low, high = auc_interval(predicted, positive, seed=seed)
        warning = None

    rho_val = float("nan")
    rho_n = 0
    if continuous_targets is not None and len(continuous_targets) == n:
        paired = [
            (float(s), float(t))
            for s, t in zip(predicted, continuous_targets)
            if t is not None and not math.isnan(float(t))
        ]
        rho_n = len(paired)
        if rho_n >= 3:
            rho_val = spearman([p[0] for p in paired], [p[1] for p in paired])

    beats_chance = (not math.isnan(low)) and (low > 0.5)
    inverted = (not math.isnan(high)) and (high < 0.5)
    if inverted and warning is None:
        warning = "95% AUC interval is entirely below 0.5 (score is anti-correlated with activity)"

    return {
        "scored": n,
        "positives": n_pos,
        "negatives": n_neg,
        "roc_auc": _clean_float(auc_val, 3),
        "auc_ci_low": _clean_float(low, 3),
        "auc_ci_high": _clean_float(high, 3),
        "beats_chance": beats_chance,
        "inverted": inverted,
        "bedroc_20": _clean_float(bed, 3),
        "ef_1pct": _clean_float(ef1, 2),
        "ef_1pct_n": ef1_n,
        "ef_5pct": _clean_float(ef5, 2),
        "ef_5pct_n": ef5_n,
        "precision_at_k": _clean_float(prec_k, 3),
        "k": k,
        "spearman_rho": _clean_float(rho_val, 3),
        "spearman_n": rho_n,
        "warning": warning,
    }
