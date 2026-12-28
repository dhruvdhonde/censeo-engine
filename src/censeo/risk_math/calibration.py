from __future__ import annotations

import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import polars as pl
import yaml
from mapie.calibration import VennAbers
from mapie.classification import SplitConformalClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

from censeo.monitoring.validation_suite import evaluate_predictions


class PrefitProba(BaseEstimator, ClassifierMixin):
    """Wraps precomputed calibrated PDs for MAPIE SplitConformalClassifier."""

    def __init__(self) -> None:
        self.classes_ = np.array([0, 1], dtype=np.int64)

    def fit(self, X: Any, y: Any = None) -> "PrefitProba":
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        p = np.clip(arr[:, 0], 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def to_2d_proba(p1: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p1, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.column_stack([1.0 - p, p])


def to_logit_2d(p1: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p1, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


def apply_venn_abers_single(
    va: VennAbers, raw_p1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in divide",
            category=RuntimeWarning,
            module=r"mapie\._venn_abers",
        )
        p_prime, p0_p1 = va.predict_proba(to_2d_proba(raw_p1))

    p_prime_arr = np.asarray(p_prime, dtype=np.float64)
    p0_p1_arr = np.asarray(p0_p1, dtype=np.float64)
    if not np.isfinite(p_prime_arr).all() or not np.isfinite(p0_p1_arr).all():
        raise ValueError("Venn-ABERS produced non-finite probability outputs.")

    va_pd = np.clip(p_prime_arr[:, 1], 1e-7, 1.0 - 1e-7)
    raw_low = p0_p1_arr[:, 0]
    raw_high = p0_p1_arr[:, 1]
    p0_gt_p1 = int(np.sum(raw_low > raw_high + 1e-12))
    va_p0 = np.clip(np.minimum(raw_low, raw_high), 0.0, 1.0)
    va_p1 = np.clip(np.maximum(raw_low, raw_high), 0.0, 1.0)
    return va_pd, va_p0, va_p1, p0_gt_p1


def fit_bagged_venn_abers(
    p_cal: np.ndarray, y_cal: np.ndarray, n_splits: int, seed: int
) -> list[VennAbers]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models: list[VennAbers] = []
    for tr_idx, _ in skf.split(p_cal, y_cal):
        va = VennAbers()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="invalid value encountered in divide",
                category=RuntimeWarning,
                module=r"mapie\._venn_abers",
            )
            va.fit(to_2d_proba(p_cal[tr_idx]), y_cal[tr_idx])
        models.append(va)
    return models


def apply_bagged_venn_abers(
    models: list[VennAbers], raw_p1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    pds: list[np.ndarray] = []
    p0s: list[np.ndarray] = []
    p1s: list[np.ndarray] = []
    total_inv = 0
    for va in models:
        pd_k, p0_k, p1_k, inv_k = apply_venn_abers_single(va, raw_p1)
        pds.append(pd_k)
        p0s.append(p0_k)
        p1s.append(p1_k)
        total_inv += inv_k
    return (
        np.clip(np.mean(pds, axis=0), 1e-7, 1.0 - 1e-7),
        np.clip(np.mean(p0s, axis=0), 0.0, 1.0),
        np.clip(np.mean(p1s, axis=0), 0.0, 1.0),
        total_inv,
    )


def apply_platt(platt: LogisticRegression, raw_p1: np.ndarray) -> np.ndarray:
    probs = platt.predict_proba(to_logit_2d(raw_p1))
    matches = np.flatnonzero(platt.classes_ == 1)
    if matches.size != 1:
        raise ValueError(f"Could not locate class 1 in Platt classes_: {platt.classes_}")
    return np.clip(np.asarray(probs[:, int(matches[0])], dtype=np.float64), 1e-7, 1.0 - 1e-7)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    arr = np.asarray(scores, dtype=np.float64)
    n = arr.size
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on an empty class slice.")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k <= 0:
        return 0.0
    if k > n:
        return 1.0
    return float(np.sort(arr)[k - 1])


def fit_mondrian_thresholds(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    cov_class_1: float,
    cov_class_0: float,
) -> dict[str, float]:
    y = np.asarray(y_cal, dtype=np.int64)
    p = np.asarray(p_cal, dtype=np.float64)
    q0 = conformal_quantile(p[y == 0], 1.0 - cov_class_0)
    q1 = conformal_quantile(1.0 - p[y == 1], 1.0 - cov_class_1)
    return {
        "cov_class_1": float(cov_class_1),
        "cov_class_0": float(cov_class_0),
        "t_low": round(float(1.0 - q1), 8),
        "t_high": round(float(q0), 8),
    }


def predict_mondrian_sets(
    p: np.ndarray, thr: dict[str, float]
) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    in_0 = arr <= float(thr["t_high"])
    in_1 = arr >= float(thr["t_low"])
    return np.column_stack([in_0, in_1]).astype(bool)


def decode_prediction_sets(
    y_pis_level: np.ndarray, cal_cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    in_0 = np.asarray(y_pis_level[:, 0], dtype=bool)
    in_1 = np.asarray(y_pis_level[:, 1], dtype=bool)

    act_zero = str(cal_cfg["singleton_zero_action"])
    act_one = str(cal_cfg["singleton_one_action"])
    act_both = str(cal_cfg["ambiguous_set_action"])
    act_empty = str(cal_cfg["empty_set_action"])

    actions = np.full(len(in_0), act_empty, dtype=object)
    sets = np.full(len(in_0), "{}", dtype=object)

    mask_zero = in_0 & ~in_1
    mask_one = ~in_0 & in_1
    mask_both = in_0 & in_1

    actions[mask_zero] = act_zero
    sets[mask_zero] = "{0}"
    actions[mask_one] = act_one
    sets[mask_one] = "{1}"
    actions[mask_both] = act_both
    sets[mask_both] = "{0,1}"
    return actions, sets


def summarize_routing(
    y_true: np.ndarray,
    y_pis_level: np.ndarray,
    actions: np.ndarray,
    *,
    method: str,
    target_cov_1: float,
    target_cov_0: float,
    t_low: float | None = None,
    t_high: float | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    in_0 = np.asarray(y_pis_level[:, 0], dtype=bool)
    in_1 = np.asarray(y_pis_level[:, 1], dtype=bool)
    covered = np.where(y == 0, in_0, in_1)
    set_sizes = in_0.astype(np.int64) + in_1.astype(np.int64)

    cov_all = float(covered.mean())
    cov_0 = float(in_0[y == 0].mean()) if np.any(y == 0) else None
    cov_1 = float(in_1[y == 1].mean()) if np.any(y == 1) else None

    action_stats: dict[str, dict[str, Any]] = {}
    for act in ("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE"):
        mask = actions == act
        cnt = int(mask.sum())
        action_stats[act] = {
            "count": cnt,
            "share": round(cnt / max(len(y), 1), 6),
            "default_rate": round(float(y[mask].mean()), 6) if cnt > 0 else None,
        }

    return {
        "method": method,
        "target_cov_class_1": round(float(target_cov_1), 4),
        "target_cov_class_0": round(float(target_cov_0), 4),
        "t_low": round(float(t_low), 6) if t_low is not None else None,
        "t_high": round(float(t_high), 6) if t_high is not None else None,
        "empirical_coverage": round(cov_all, 6),
        "coverage_class_0": round(cov_0, 6) if cov_0 is not None else None,
        "coverage_class_1": round(cov_1, 6) if cov_1 is not None else None,
        "avg_set_size": round(float(set_sizes.mean()), 6),
        "empty_set_rate": round(float((set_sizes == 0).mean()), 6),
        "actions": action_stats,
    }


def save_diagnostics_plot(
    y_test: np.ndarray,
    raw_test: np.ndarray,
    platt_test: np.ndarray,
    va_test: np.ndarray,
    primary_actions: np.ndarray,
    primary_profile_name: str,
    primary_thr: dict[str, float],
    test_routing: dict[str, dict[str, Any]],
    profile_order: list[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))

    for label, probs, style in (
        ("Raw LightGBM Mono", raw_test, "s--"),
        ("Platt Smooth (Primary)", platt_test, "o-"),
        ("VA Bagged 5-Fold (Chall.)", va_test, "^:"),
    ):
        order = np.argsort(probs, kind="mergesort")
        chunks_y = np.array_split(y_test[order], 10)
        chunks_p = np.array_split(probs[order], 10)
        mp = [float(cp.mean()) for cp in chunks_p if cp.size > 0]
        obs = [float(cy.mean()) for cy in chunks_y if cy.size > 0]
        axes[0].plot(mp, obs, style, linewidth=1.7, markersize=4.5, label=label)
    axes[0].plot([0, 1], [0, 1], ":", color="gray", label="Perfect")
    axes[0].set_title("Test Reliability Diagram (10 Bins)")
    axes[0].set_xlabel("Mean Predicted PD")
    axes[0].set_ylabel("Observed Default Rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    x = np.arange(len(profile_order))
    width = 0.25
    colors = {"AUTO_APPROVE": "#2e8b57", "HUMAN_REVIEW": "#d99b00", "AUTO_DECLINE": "#c0392b"}
    for i, act in enumerate(("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE")):
        shares = [test_routing[p]["actions"][act]["share"] * 100.0 for p in profile_order]
        drs = [test_routing[p]["actions"][act]["default_rate"] for p in profile_order]
        bars = axes[1].bar(x + (i - 1) * width, shares, width, label=act, color=colors[act])
        for bar, dr in zip(bars, drs):
            h = bar.get_height()
            txt = f"{h:.0f}%\n{dr*100:.1f}%" if dr is not None else f"{h:.0f}%"
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(profile_order, fontsize=8)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Share (%)  |  Label: Share / Default Rate")
    axes[1].set_title("Marginal vs. Mondrian 3-Way Routing (Test)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(axis="y", alpha=0.25)

    bins = np.linspace(0.0, 1.0, 31)
    for act in ("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE"):
        vals = platt_test[primary_actions == act]
        if vals.size > 0:
            axes[2].hist(vals, bins=bins, alpha=0.65, label=act, color=colors[act])
    axes[2].axvline(primary_thr["t_low"], color="#1f4e78", linestyle="--", linewidth=1.3, label=f"t_low={primary_thr['t_low']:.3f}")
    axes[2].axvline(primary_thr["t_high"], color="#7a1f1f", linestyle="--", linewidth=1.3, label=f"t_high={primary_thr['t_high']:.3f}")
    axes[2].set_title(f"Platt PD by Action ({primary_profile_name})")
    axes[2].set_xlabel("Calibrated PD (Platt Smooth)")
    axes[2].set_ylabel("Loan Count (Test)")
    axes[2].legend(fontsize=7.5)
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_stage1_calibration(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    ds = cfg["dataset"]
    lgb_cfg = cfg["lgbm"]
    cal_cfg = cfg["calibration"]
    track_cfg = cfg["tracking"]

    target_col = str(ds["target_col"])
    preds_path = Path(lgb_cfg["output_dir"]) / "stage1_lgbm_predictions.parquet"
    out_dir = Path(cal_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not preds_path.exists():
        raise FileNotFoundError(f"Missing LightGBM predictions: {preds_path}")

    df = pl.read_parquet(preds_path)
    required_cols = {"row_id", "split", target_col, "lgbm_mono_pd"}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in predictions parquet: {missing}")

    va_share = float(cal_cfg["venn_abers_share"])
    if not (0.1 <= va_share <= 0.9):
        raise ValueError("venn_abers_share must be between 0.1 and 0.9.")
    cal_seed = int(cal_cfg["cal_split_seed"])
    platt_alpha = float(cal_cfg.get("platt_alpha", 0.01))
    va_bag_folds = int(cal_cfg.get("va_bag_folds", 5))
    marginal_conf = float(cal_cfg.get("marginal_ref_confidence_level", 0.90))
    primary_profile_name = str(cal_cfg["primary_mondrian_profile"])
    mondrian_profiles: list[dict[str, Any]] = list(cal_cfg["mondrian_profiles"])

    profile_names = [str(p["name"]) for p in mondrian_profiles]
    if primary_profile_name not in profile_names:
        raise ValueError("primary_mondrian_profile must match a name in mondrian_profiles.")

    cal_df = df.filter(pl.col("split") == "cal")
    if cal_df.height < 100:
        raise ValueError("Calibration split is too small for two-stage calibration + conformal.")

    cal_pos = np.arange(cal_df.height)
    cal_y_all = cal_df[target_col].to_numpy().astype(np.int64)
    idx_fit, idx_cp = train_test_split(
        cal_pos,
        test_size=(1.0 - va_share),
        stratify=cal_y_all,
        random_state=cal_seed,
    )
    cal_va_df = cal_df[idx_fit.tolist()].with_columns(pl.lit("cal_va").alias("cal_role"))
    cal_cp_df = cal_df[idx_cp.tolist()].with_columns(pl.lit("cal_cp").alias("cal_role"))

    train_df = df.filter(pl.col("split") == "train").with_columns(pl.lit("train").alias("cal_role"))
    val_df = df.filter(pl.col("split") == "val").with_columns(pl.lit("val").alias("cal_role"))
    test_df = df.filter(pl.col("split") == "test").with_columns(pl.lit("test").alias("cal_role"))

    p_fit = cal_va_df["lgbm_mono_pd"].to_numpy().astype(np.float64)
    y_fit = cal_va_df[target_col].to_numpy().astype(np.int64)
    p_cp = cal_cp_df["lgbm_mono_pd"].to_numpy().astype(np.float64)
    y_cp = cal_cp_df[target_col].to_numpy().astype(np.int64)

    platt = LogisticRegression(alpha=platt_alpha, solver="lbfgs")
    platt.fit(to_logit_2d(p_fit), y_fit)
    platt_slope = float(platt.coef_[0, 0])
    platt_intercept = float(platt.intercept_[0])
    if platt_slope <= 0.0:
        raise ValueError(f"Platt slope must be positive to preserve monotonicity, got {platt_slope}")

    va_models = fit_bagged_venn_abers(p_fit, y_fit, n_splits=va_bag_folds, seed=cal_seed)

    platt_cp = apply_platt(platt, p_cp)
    mondrian_thresholds: dict[str, dict[str, float]] = {}
    for prof in mondrian_profiles:
        pname = str(prof["name"])
        mondrian_thresholds[pname] = fit_mondrian_thresholds(
            platt_cp,
            y_cp,
            cov_class_1=float(prof["cov_class_1"]),
            cov_class_0=float(prof["cov_class_0"]),
        )

    cp_marginal = SplitConformalClassifier(
        estimator=PrefitProba(),
        confidence_level=marginal_conf,
        conformity_score="lac",
        prefit=True,
    )
    cp_marginal.conformalize(platt_cp.reshape(-1, 1), y_cp)

    role_frames = {
        "train": train_df,
        "val": val_df,
        "cal_va": cal_va_df,
        "cal_cp": cal_cp_df,
        "test": test_df,
    }

    scored_frames: list[pl.DataFrame] = []
    role_data: dict[str, dict[str, Any]] = {}
    p0_gt_p1_counts: dict[str, int] = {}

    for role, sub in role_frames.items():
        raw_pd = np.asarray(sub["lgbm_mono_pd"].to_numpy(), dtype=np.float64)
        y_arr = sub[target_col].to_numpy().astype(np.int64)
        platt_pd = apply_platt(platt, raw_pd)
        va_pd, va_p0, va_p1, inv_cnt = apply_bagged_venn_abers(va_models, raw_pd)
        p0_gt_p1_counts[role] = inv_cnt

        order = np.argsort(raw_pd, kind="mergesort")
        if np.any(np.diff(platt_pd[order]) < -1e-12):
            raise ValueError(f"Platt monotonicity check failed on role '{role}'.")

        cols: dict[str, Any] = {
            "row_id": sub["row_id"],
            "split": sub["split"],
            "cal_role": sub["cal_role"],
            target_col: y_arr,
            "raw_pd": raw_pd,
            "calibrated_pd": platt_pd,
            "platt_pd": platt_pd,
            "va_bag_pd": va_pd,
            "va_p0": va_p0,
            "va_p1": va_p1,
            "va_width": va_p1 - va_p0,
        }

        sets_by_profile: dict[str, np.ndarray] = {}
        actions_by_profile: dict[str, np.ndarray] = {}
        for pname in profile_names:
            pis_m = predict_mondrian_sets(platt_pd, mondrian_thresholds[pname])
            acts_m, strs_m = decode_prediction_sets(pis_m, cal_cfg)
            cols[f"action_{pname}"] = acts_m.tolist()
            cols[f"set_{pname}"] = strs_m.tolist()
            sets_by_profile[pname] = pis_m
            actions_by_profile[pname] = acts_m

        _, pis_marg = cp_marginal.predict_set(platt_pd.reshape(-1, 1))
        pis_marg_2d = np.asarray(pis_marg, dtype=bool)
        if pis_marg_2d.ndim == 3:
            pis_marg_2d = pis_marg_2d[:, :, 0]
        marg_name = f"marginal_{int(round(marginal_conf * 100))}"
        acts_g, strs_g = decode_prediction_sets(pis_marg_2d, cal_cfg)
        cols[f"action_{marg_name}"] = acts_g.tolist()
        cols[f"set_{marg_name}"] = strs_g.tolist()
        sets_by_profile[marg_name] = pis_marg_2d
        actions_by_profile[marg_name] = acts_g

        scored_frames.append(pl.DataFrame(cols))
        role_data[role] = {
            "y": y_arr,
            "raw_pd": raw_pd,
            "platt_pd": platt_pd,
            "va_pd": va_pd,
            "va_p0": va_p0,
            "va_p1": va_p1,
            "pis": sets_by_profile,
            "actions": actions_by_profile,
        }

    all_preds_df = pl.concat(scored_frames)

    cal_metrics: dict[str, dict[str, Any]] = {}
    cal_comp_rows: list[dict[str, Any]] = []
    ll_metrics: dict[str, float] = {}

    for key, label in (
        ("raw_pd", "raw_lgbm_monotonic"),
        ("platt_pd", "platt_sigmoid_primary"),
        ("va_pd", "va_bagged_5fold_challenger"),
    ):
        tr_m = evaluate_predictions(role_data["train"]["y"], role_data["train"][key])
        tr_gini = float(tr_m["discrimination"]["gini"])
        for split_name in ("val", "test"):
            m = evaluate_predictions(
                role_data[split_name]["y"],
                role_data[split_name][key],
                expected_probs=role_data["train"][key],
                reference_gini=tr_gini,
            )
            ll = round(
                float(log_loss(role_data[split_name]["y"], np.clip(role_data[split_name][key], 1e-7, 1.0 - 1e-7))),
                6,
            )
            cal_metrics[f"{split_name}_{key}"] = m
            ll_metrics[f"{split_name}_{key}"] = ll
            cal_comp_rows.append(
                {
                    "split": split_name,
                    "variant": label,
                    "roc_auc": m["discrimination"]["roc_auc"],
                    "gini": m["discrimination"]["gini"],
                    "ks": m["discrimination"]["ks"],
                    "log_loss": ll,
                    "brier": m["calibration"]["brier_score"],
                    "oe_ratio": m["calibration"]["oe_ratio"],
                    "ece_10bin": m["calibration"]["ece_10bin"],
                    "decile_reversals": m["rank_ordering"]["decile_reversals"],
                    "psi_vs_train": m["stability"]["psi_vs_train"],
                    "disc_status": m["discrimination"]["status"],
                    "cal_status": m["calibration"]["status"],
                    "rank_status": m["rank_ordering"]["status"],
                    "stab_status": m["stability"]["status"],
                }
            )
    cal_comp_df = pd.DataFrame(cal_comp_rows)

    marg_name = f"marginal_{int(round(marginal_conf * 100))}"
    all_profile_order = [marg_name] + profile_names

    conformal_summary: dict[str, dict[str, Any]] = {}
    routing_rows: list[dict[str, Any]] = []
    for role in ("val", "test"):
        conformal_summary[role] = {}
        for pname in all_profile_order:
            if pname == marg_name:
                summary = summarize_routing(
                    role_data[role]["y"],
                    role_data[role]["pis"][pname],
                    role_data[role]["actions"][pname],
                    method="marginal_lac_ref",
                    target_cov_1=marginal_conf,
                    target_cov_0=marginal_conf,
                )
            else:
                thr = mondrian_thresholds[pname]
                summary = summarize_routing(
                    role_data[role]["y"],
                    role_data[role]["pis"][pname],
                    role_data[role]["actions"][pname],
                    method="mondrian_class_conditional",
                    target_cov_1=thr["cov_class_1"],
                    target_cov_0=thr["cov_class_0"],
                    t_low=thr["t_low"],
                    t_high=thr["t_high"],
                )
            conformal_summary[role][pname] = summary
            for act in ("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE"):
                astat = summary["actions"][act]
                routing_rows.append(
                    {
                        "split": role,
                        "profile": pname,
                        "method": summary["method"],
                        "target_cov_class_1": summary["target_cov_class_1"],
                        "target_cov_class_0": summary["target_cov_class_0"],
                        "t_low": summary["t_low"],
                        "t_high": summary["t_high"],
                        "empirical_coverage": summary["empirical_coverage"],
                        "coverage_class_1": summary["coverage_class_1"],
                        "coverage_class_0": summary["coverage_class_0"],
                        "avg_set_size": summary["avg_set_size"],
                        "empty_set_rate": summary["empty_set_rate"],
                        "action": act,
                        "count": astat["count"],
                        "share": astat["share"],
                        "default_rate": astat["default_rate"],
                    }
                )
    routing_df = pd.DataFrame(routing_rows)

    width_test = role_data["test"]["va_p1"] - role_data["test"]["va_p0"]
    width_stats_test = {
        "mean": round(float(width_test.mean()), 6),
        "median": round(float(np.median(width_test)), 6),
        "p95": round(float(np.quantile(width_test, 0.95)), 6),
        "max": round(float(width_test.max()), 6),
        "p0_gt_p1_count_test": p0_gt_p1_counts["test"],
    }

    preds_out = out_dir / "stage1_calibrated_predictions.parquet"
    comp_out = out_dir / "stage1_calibration_comparison.csv"
    routing_out = out_dir / "conformal_routing_summary.csv"
    plot_out = out_dir / "calibration_conformal_diagnostics.png"
    bundle_out = out_dir / "calibration_bundle.joblib"
    report_out = out_dir / "validation_report.json"

    all_preds_df.write_parquet(preds_out)
    cal_comp_df.to_csv(comp_out, index=False)
    routing_df.to_csv(routing_out, index=False)
    save_diagnostics_plot(
        role_data["test"]["y"],
        role_data["test"]["raw_pd"],
        role_data["test"]["platt_pd"],
        role_data["test"]["va_pd"],
        role_data["test"]["actions"][primary_profile_name],
        primary_profile_name,
        mondrian_thresholds[primary_profile_name],
        conformal_summary["test"],
        all_profile_order,
        plot_out,
    )

    bundle = {
        "primary_calibrator_name": "platt_sigmoid",
        "platt_calibrator": platt,
        "va_bag_models": va_models,
        "primary_mondrian_profile": primary_profile_name,
        "mondrian_thresholds": mondrian_thresholds,
        "marginal_conformal_ref": cp_marginal,
        "cal_config": cal_cfg,
    }
    joblib.dump(bundle, bundle_out)

    loaded = joblib.load(bundle_out)
    sample_raw = role_data["test"]["raw_pd"][:25]
    platt_reload = apply_platt(loaded["platt_calibrator"], sample_raw)
    va_reload, _, _, _ = apply_bagged_venn_abers(loaded["va_bag_models"], sample_raw)
    pis_reload = predict_mondrian_sets(
        platt_reload, loaded["mondrian_thresholds"][primary_profile_name]
    )
    reload_ok = bool(
        np.allclose(platt_reload, role_data["test"]["platt_pd"][:25], atol=1e-12)
        and np.allclose(va_reload, role_data["test"]["va_pd"][:25], atol=1e-12)
        and np.array_equal(pis_reload, role_data["test"]["pis"][primary_profile_name][:25])
    )
    if not reload_ok:
        raise RuntimeError("Saved calibration_bundle.joblib failed reload consistency check.")

    report: dict[str, Any] = {
        "module_name": "stage1_platt_va_mondrian_router",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_predictions": str(preds_path),
        "primary_calibrator": "platt_sigmoid",
        "challenger_calibrator": f"va_bagged_{va_bag_folds}fold",
        "platt_params": {
            "alpha": platt_alpha,
            "slope": round(platt_slope, 6),
            "intercept": round(platt_intercept, 6),
            "strict_monotonic_check": "PASS",
        },
        "cal_split_sizes": {
            "cal_va_fit": cal_va_df.height,
            "cal_cp_conformalize": cal_cp_df.height,
            "cal_va_default_rate": round(float(cal_va_df[target_col].mean()), 6),
            "cal_cp_default_rate": round(float(cal_cp_df[target_col].mean()), 6),
        },
        "primary_mondrian_profile": primary_profile_name,
        "mondrian_thresholds": mondrian_thresholds,
        "p0_p1_width_test": width_stats_test,
        "log_loss": ll_metrics,
        "calibration_metrics": cal_metrics,
        "conformal_summary": conformal_summary,
        "bundle_reload_check": "PASS",
    }

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(track_cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(track_cfg["experiment_name"])

    with mlflow.start_run(run_name="stage1_platt_va_mondrian_router") as run:
        mlflow.log_params(
            {
                "primary_calibrator": "platt_sigmoid",
                "platt_alpha": platt_alpha,
                "platt_slope": round(platt_slope, 6),
                "challenger_calibrator": f"va_bagged_{va_bag_folds}fold",
                "primary_mondrian_profile": primary_profile_name,
                "cal_va_rows": cal_va_df.height,
                "cal_cp_rows": cal_cp_df.height,
                "cal_split_seed": cal_seed,
            }
        )
        for key, prefix in (("raw_pd", "raw"), ("platt_pd", "platt"), ("va_pd", "vabag")):
            tm = cal_metrics[f"test_{key}"]
            mlflow.log_metrics(
                {
                    f"test_{prefix}_auc": tm["discrimination"]["roc_auc"],
                    f"test_{prefix}_log_loss": ll_metrics[f"test_{key}"],
                    f"test_{prefix}_brier": tm["calibration"]["brier_score"],
                    f"test_{prefix}_ece": tm["calibration"]["ece_10bin"],
                    f"test_{prefix}_oe_ratio": tm["calibration"]["oe_ratio"],
                    f"test_{prefix}_decile_reversals": tm["rank_ordering"]["decile_reversals"],
                    f"test_{prefix}_psi": tm["stability"]["psi_vs_train"],
                }
            )
        for pname in all_profile_order:
            cs = conformal_summary["test"][pname]
            mlflow.log_metrics(
                {
                    f"test_{pname}_cov_all": cs["empirical_coverage"],
                    f"test_{pname}_cov_c1": cs["coverage_class_1"],
                    f"test_{pname}_cov_c0": cs["coverage_class_0"],
                    f"test_{pname}_aa_share": cs["actions"]["AUTO_APPROVE"]["share"],
                    f"test_{pname}_hr_share": cs["actions"]["HUMAN_REVIEW"]["share"],
                    f"test_{pname}_ad_share": cs["actions"]["AUTO_DECLINE"]["share"],
                }
            )
            aa_dr = cs["actions"]["AUTO_APPROVE"]["default_rate"]
            if aa_dr is not None:
                mlflow.log_metric(f"test_{pname}_aa_dr", aa_dr)

        for art in (comp_out, routing_out, plot_out, report_out, bundle_out):
            mlflow.log_artifact(str(art))
        report["mlflow_run_id"] = str(run.info.run_id)

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "mlflow_run_id": report["mlflow_run_id"],
        "bundle_reload_check": report["bundle_reload_check"],
        "platt_params": report["platt_params"],
        "p0_p1_width_test": width_stats_test,
        "mondrian_thresholds": mondrian_thresholds,
        "test_calibration_comparison": [r for r in cal_comp_rows if r["split"] == "test"],
        "test_conformal_routing": conformal_summary["test"],
    }


if __name__ == "__main__":
    print(json.dumps(run_stage1_calibration(), indent=2))