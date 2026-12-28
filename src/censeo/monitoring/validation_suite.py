from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2, ks_2samp
from sklearn.metrics import brier_score_loss, roc_auc_score


def compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    bad_probs = y_prob[y_true == 1]
    good_probs = y_prob[y_true == 0]
    if bad_probs.size == 0 or good_probs.size == 0:
        raise ValueError("KS requires both positive (1) and negative (0) examples.")
    return float(ks_2samp(bad_probs, good_probs).statistic)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / n_total) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if edges.size < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, None)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_decile_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    order = np.argsort(y_prob, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = y_prob[order]
    chunks_y = np.array_split(y_sorted, n_bins)
    chunks_p = np.array_split(p_sorted, n_bins)

    rows: list[dict[str, Any]] = []
    bad_rates: list[float] = []
    for idx, (cy, cp) in enumerate(zip(chunks_y, chunks_p), start=1):
        if cy.size == 0:
            continue
        br = float(cy.mean())
        bad_rates.append(br)
        rows.append(
            {
                "decile": idx,
                "count": int(cy.size),
                "defaults": int(cy.sum()),
                "bad_rate": round(br, 6),
                "mean_pred_pd": round(float(cp.mean()), 6),
            }
        )

    reversals = sum(1 for i in range(1, len(bad_rates)) if bad_rates[i] < bad_rates[i - 1])
    return {"deciles": rows, "reversals": int(reversals)}


def compute_hosmer_lemeshow(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float | int | None]:
    order = np.argsort(y_prob, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = np.clip(y_prob[order], 1e-6, 1.0 - 1e-6)
    chunks_y = np.array_split(y_sorted, n_bins)
    chunks_p = np.array_split(p_sorted, n_bins)

    stat = 0.0
    used_bins = 0
    for cy, cp in zip(chunks_y, chunks_p):
        n_k = float(cy.size)
        if n_k == 0:
            continue
        obs = float(cy.sum())
        exp = float(cp.sum())
        p_bar = exp / n_k
        denom = n_k * p_bar * (1.0 - p_bar)
        if denom <= 0.0:
            continue
        stat += ((obs - exp) ** 2) / denom
        used_bins += 1

    if used_bins < 3:
        return {"stat": None, "df": None, "p_value": None}
    df = used_bins - 2
    p_value = float(1.0 - chi2.cdf(stat, df))
    return {"stat": round(float(stat), 4), "df": int(df), "p_value": round(p_value, 6)}


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    expected_probs: np.ndarray | None = None,
    reference_gini: float | None = None,
) -> dict[str, Any]:
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    if y_arr.shape != p_arr.shape:
        raise ValueError("y_true and y_prob must have identical shapes.")

    auc = float(roc_auc_score(y_arr, p_arr))
    gini = 2.0 * auc - 1.0
    ks = compute_ks(y_arr, p_arr)

    brier = float(brier_score_loss(y_arr, p_arr))
    obs_rate = float(y_arr.mean())
    mean_pred = float(p_arr.mean())
    base_brier = float(np.mean((y_arr - obs_rate) ** 2))
    bss = float(1.0 - (brier / base_brier)) if base_brier > 0.0 else None
    oe_ratio = float(obs_rate / mean_pred) if mean_pred > 0.0 else None
    ece = compute_ece(y_arr, p_arr, n_bins=10)
    hl = compute_hosmer_lemeshow(y_arr, p_arr, n_bins=10)

    decile_info = compute_decile_summary(y_arr, p_arr, n_bins=10)
    reversals = decile_info["reversals"]

    psi: float | None = None
    if expected_probs is not None:
        exp_arr = np.clip(np.asarray(expected_probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        psi = compute_psi(exp_arr, p_arr, n_bins=10)

    gini_drop: float | None = None
    if reference_gini is not None and reference_gini > 0.0:
        gini_drop = float((reference_gini - gini) / reference_gini)

    if auc >= 0.95 or gini < 0.25 or (gini_drop is not None and gini_drop >= 0.20):
        disc_status = "RED"
    elif gini >= 0.40 and ks >= 0.30 and (gini_drop is None or gini_drop < 0.10):
        disc_status = "GREEN"
    else:
        disc_status = "AMBER"

    if oe_ratio is None or oe_ratio > 1.50 or oe_ratio < 0.70:
        cal_status = "RED"
    elif 0.85 <= oe_ratio <= 1.20:
        cal_status = "GREEN"
    else:
        cal_status = "AMBER"

    if reversals == 0:
        rank_status = "GREEN"
    elif reversals == 1:
        rank_status = "AMBER"
    else:
        rank_status = "RED"

    if psi is None:
        stab_status = "NOT_APPLICABLE"
    elif psi < 0.10:
        stab_status = "GREEN"
    elif psi <= 0.25:
        stab_status = "AMBER"
    else:
        stab_status = "RED"

    return {
        "n_rows": int(y_arr.size),
        "observed_default_rate": round(obs_rate, 6),
        "mean_predicted_pd": round(mean_pred, 6),
        "discrimination": {
            "roc_auc": round(auc, 6),
            "gini": round(gini, 6),
            "ks": round(ks, 6),
            "gini_drop_vs_train": round(gini_drop, 6) if gini_drop is not None else None,
            "status": disc_status,
        },
        "calibration": {
            "brier_score": round(brier, 6),
            "brier_skill_score": round(bss, 6) if bss is not None else None,
            "oe_ratio": round(oe_ratio, 6) if oe_ratio is not None else None,
            "ece_10bin": round(ece, 6),
            "hosmer_lemeshow": hl,
            "status": cal_status,
        },
        "rank_ordering": {
            "decile_reversals": reversals,
            "deciles": decile_info["deciles"],
            "status": rank_status,
        },
        "stability": {
            "psi_vs_train": round(psi, 6) if psi is not None else None,
            "status": stab_status,
        },
    }