from __future__ import annotations

import json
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
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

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


def apply_venn_abers(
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
    raw_lower = p0_p1_arr[:, 0]
    raw_upper = p0_p1_arr[:, 1]
    p0_gt_p1 = int(np.sum(raw_lower > raw_upper + 1e-12))
    va_p0 = np.clip(np.minimum(raw_lower, raw_upper), 0.0, 1.0)
    va_p1 = np.clip(np.maximum(raw_lower, raw_upper), 0.0, 1.0)
    return va_pd, va_p0, va_p1, p0_gt_p1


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


def summarize_conformal_level(
    y_true: np.ndarray,
    y_pis_level: np.ndarray,
    actions: np.ndarray,
    conf_level: float,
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
        "target_coverage": round(float(conf_level), 4),
        "empirical_coverage": round(cov_all, 6),
        "coverage_gap": round(cov_all - float(conf_level), 6),
        "coverage_class_0": round(cov_0, 6) if cov_0 is not None else None,
        "coverage_class_1": round(cov_1, 6) if cov_1 is not None else None,
        "avg_set_size": round(float(set_sizes.mean()), 6),
        "empty_set_rate": round(float((set_sizes == 0).mean()), 6),
        "actions": action_stats,
    }


def save_diagnostics_plot(
    y_test: np.ndarray,
    raw_test: np.ndarray,
    va_test: np.ndarray,
    actions_primary: np.ndarray,
    primary_conf: float,
    test_routing_by_level: dict[float, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    for label, probs, style in (
        ("Raw LightGBM Mono", raw_test, "s--"),
        ("Venn-ABERS Calibrated", va_test, "o-"),
    ):
        order = np.argsort(probs, kind="mergesort")
        chunks_y = np.array_split(y_test[order], 10)
        chunks_p = np.array_split(probs[order], 10)
        mp = [float(cp.mean()) for cp in chunks_p if cp.size > 0]
        obs = [float(cy.mean()) for cy in chunks_y if cy.size > 0]
        axes[0].plot(mp, obs, style, linewidth=1.8, markersize=4.5, label=label)
    axes[0].plot([0, 1], [0, 1], ":", color="gray", label="Perfect")
    axes[0].set_title("Test Reliability Diagram (10 Bins)")
    axes[0].set_xlabel("Mean Predicted PD")
    axes[0].set_ylabel("Observed Default Rate")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    levels = sorted(test_routing_by_level.keys())
    x = np.arange(len(levels))
    width = 0.25
    colors = {"AUTO_APPROVE": "#2e8b57", "HUMAN_REVIEW": "#d99b00", "AUTO_DECLINE": "#c0392b"}
    for i, act in enumerate(("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE")):
        shares = [test_routing_by_level[lv]["actions"][act]["share"] * 100.0 for lv in levels]
        drs = [test_routing_by_level[lv]["actions"][act]["default_rate"] for lv in levels]
        bars = axes[1].bar(x + (i - 1) * width, shares, width, label=act, color=colors[act])
        for bar, dr in zip(bars, drs):
            h = bar.get_height()
            txt = f"{h:.1f}%\nDR:{dr*100:.1f}%" if dr is not None else f"{h:.1f}%"
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{int(round(lv * 100))}% Cov" for lv in levels])
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Share of Applications (%)")
    axes[1].set_title("Conformal 3-Way Routing (Test)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    bins = np.linspace(0.0, 1.0, 31)
    for act in ("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE"):
        vals = va_test[actions_primary == act]
        if vals.size > 0:
            axes[2].hist(vals, bins=bins, alpha=0.65, label=act, color=colors[act])
    axes[2].set_title(f"Calibrated PD by Action ({int(round(primary_conf * 100))}% Cov)")
    axes[2].set_xlabel("Venn-ABERS Calibrated PD")
    axes[2].set_ylabel("Loan Count (Test)")
    axes[2].legend(fontsize=8)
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
    conf_levels = [float(x) for x in cal_cfg["confidence_levels"]]
    primary_conf = float(cal_cfg["primary_confidence_level"])
    if primary_conf not in conf_levels:
        raise ValueError("primary_confidence_level must be listed in confidence_levels.")
    primary_idx = conf_levels.index(primary_conf)
    conf_score = str(cal_cfg["conformal_conformity_score"])

    cal_df = df.filter(pl.col("split") == "cal")
    if cal_df.height < 100:
        raise ValueError("Calibration split is too small for two-stage Venn-ABERS + Conformal.")

    cal_pos = np.arange(cal_df.height)
    cal_y_all = cal_df[target_col].to_numpy().astype(np.int64)
    idx_va, idx_cp = train_test_split(
        cal_pos,
        test_size=(1.0 - va_share),
        stratify=cal_y_all,
        random_state=cal_seed,
    )
    cal_va_df = cal_df[idx_va.tolist()].with_columns(pl.lit("cal_va").alias("cal_role"))
    cal_cp_df = cal_df[idx_cp.tolist()].with_columns(pl.lit("cal_cp").alias("cal_role"))

    train_df = df.filter(pl.col("split") == "train").with_columns(pl.lit("train").alias("cal_role"))
    val_df = df.filter(pl.col("split") == "val").with_columns(pl.lit("val").alias("cal_role"))
    test_df = df.filter(pl.col("split") == "test").with_columns(pl.lit("test").alias("cal_role"))

    va = VennAbers()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in divide",
            category=RuntimeWarning,
            module=r"mapie\._venn_abers",
        )
        va.fit(
            to_2d_proba(cal_va_df["lgbm_mono_pd"].to_numpy()),
            cal_va_df[target_col].to_numpy().astype(np.int64),
        )

    cal_cp_va, _, _, _ = apply_venn_abers(va, cal_cp_df["lgbm_mono_pd"].to_numpy())
    cal_cp_y = cal_cp_df[target_col].to_numpy().astype(np.int64)

    cp = SplitConformalClassifier(
        estimator=PrefitProba(),
        confidence_level=conf_levels,
        conformity_score=conf_score,
        prefit=True,
    )
    cp.conformalize(cal_cp_va.reshape(-1, 1), cal_cp_y)

    role_frames = {
        "train": train_df,
        "val": val_df,
        "cal_va": cal_va_df,
        "cal_cp": cal_cp_df,
        "test": test_df,
    }

    scored_frames: list[pl.DataFrame] = []
    role_data: dict[str, dict[str, Any]] = {}
    p0_gt_p1_total: dict[str, int] = {}

    for role, sub in role_frames.items():
        raw_pd = np.asarray(sub["lgbm_mono_pd"].to_numpy(), dtype=np.float64)
        y_arr = sub[target_col].to_numpy().astype(np.int64)
        va_pd, va_p0, va_p1, p0_gt_p1 = apply_venn_abers(va, raw_pd)
        p0_gt_p1_total[role] = p0_gt_p1

        _, y_pis = cp.predict_set(va_pd.reshape(-1, 1))
        y_pis_arr = np.asarray(y_pis, dtype=bool)
        if y_pis_arr.ndim == 2:
            y_pis_arr = y_pis_arr[:, :, None]

        cols: dict[str, Any] = {
            "row_id": sub["row_id"],
            "split": sub["split"],
            "cal_role": sub["cal_role"],
            target_col: y_arr,
            "raw_pd": raw_pd,
            "va_pd": va_pd,
            "va_p0": va_p0,
            "va_p1": va_p1,
            "va_width": va_p1 - va_p0,
        }
        level_actions: dict[float, np.ndarray] = {}
        for lv_idx, lv in enumerate(conf_levels):
            tag = str(int(round(lv * 100)))
            acts, sets = decode_prediction_sets(y_pis_arr[:, :, lv_idx], cal_cfg)
            cols[f"action_{tag}"] = acts.tolist()
            cols[f"set_{tag}"] = sets.tolist()
            level_actions[lv] = acts

        scored_frames.append(pl.DataFrame(cols))
        role_data[role] = {
            "y": y_arr,
            "raw_pd": raw_pd,
            "va_pd": va_pd,
            "va_p0": va_p0,
            "va_p1": va_p1,
            "y_pis": y_pis_arr,
            "actions": level_actions,
        }

    all_preds_df = pl.concat(scored_frames)

    train_raw_metrics = evaluate_predictions(role_data["train"]["y"], role_data["train"]["raw_pd"])
    train_va_metrics = evaluate_predictions(role_data["train"]["y"], role_data["train"]["va_pd"])
    train_raw_gini = float(train_raw_metrics["discrimination"]["gini"])
    train_va_gini = float(train_va_metrics["discrimination"]["gini"])

    val_raw_metrics = evaluate_predictions(
        role_data["val"]["y"],
        role_data["val"]["raw_pd"],
        expected_probs=role_data["train"]["raw_pd"],
        reference_gini=train_raw_gini,
    )
    val_va_metrics = evaluate_predictions(
        role_data["val"]["y"],
        role_data["val"]["va_pd"],
        expected_probs=role_data["train"]["va_pd"],
        reference_gini=train_va_gini,
    )
    test_raw_metrics = evaluate_predictions(
        role_data["test"]["y"],
        role_data["test"]["raw_pd"],
        expected_probs=role_data["train"]["raw_pd"],
        reference_gini=train_raw_gini,
    )
    test_va_metrics = evaluate_predictions(
        role_data["test"]["y"],
        role_data["test"]["va_pd"],
        expected_probs=role_data["train"]["va_pd"],
        reference_gini=train_va_gini,
    )

    ll_metrics = {
        "val_raw": round(float(log_loss(role_data["val"]["y"], np.clip(role_data["val"]["raw_pd"], 1e-7, 1 - 1e-7))), 6),
        "val_va": round(float(log_loss(role_data["val"]["y"], np.clip(role_data["val"]["va_pd"], 1e-7, 1 - 1e-7))), 6),
        "test_raw": round(float(log_loss(role_data["test"]["y"], np.clip(role_data["test"]["raw_pd"], 1e-7, 1 - 1e-7))), 6),
        "test_va": round(float(log_loss(role_data["test"]["y"], np.clip(role_data["test"]["va_pd"], 1e-7, 1 - 1e-7))), 6),
    }

    def comp_row(split_name: str, variant: str, m: dict[str, Any], ll: float) -> dict[str, Any]:
        return {
            "split": split_name,
            "variant": variant,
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

    cal_comp_rows = [
        comp_row("val", "raw_lgbm_monotonic", val_raw_metrics, ll_metrics["val_raw"]),
        comp_row("val", "venn_abers_calibrated", val_va_metrics, ll_metrics["val_va"]),
        comp_row("test", "raw_lgbm_monotonic", test_raw_metrics, ll_metrics["test_raw"]),
        comp_row("test", "venn_abers_calibrated", test_va_metrics, ll_metrics["test_va"]),
    ]
    cal_comp_df = pd.DataFrame(cal_comp_rows)

    conformal_summary: dict[str, dict[str, Any]] = {}
    routing_rows: list[dict[str, Any]] = []
    for role in ("val", "test"):
        conformal_summary[role] = {}
        for lv_idx, lv in enumerate(conf_levels):
            s = summarize_conformal_level(
                role_data[role]["y"],
                role_data[role]["y_pis"][:, :, lv_idx],
                role_data[role]["actions"][lv],
                lv,
            )
            key = str(int(round(lv * 100)))
            conformal_summary[role][key] = s
            for act in ("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE"):
                astat = s["actions"][act]
                routing_rows.append(
                    {
                        "split": role,
                        "confidence_level": lv,
                        "empirical_coverage": s["empirical_coverage"],
                        "coverage_class_0": s["coverage_class_0"],
                        "coverage_class_1": s["coverage_class_1"],
                        "avg_set_size": s["avg_set_size"],
                        "empty_set_rate": s["empty_set_rate"],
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
        "p0_gt_p1_count_test": p0_gt_p1_total["test"],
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

    test_routing_by_level = {lv: conformal_summary["test"][str(int(round(lv * 100)))] for lv in conf_levels}
    save_diagnostics_plot(
        role_data["test"]["y"],
        role_data["test"]["raw_pd"],
        role_data["test"]["va_pd"],
        role_data["test"]["actions"][primary_conf],
        primary_conf,
        test_routing_by_level,
        plot_out,
    )

    bundle = {
        "venn_abers": va,
        "conformal_classifier": cp,
        "confidence_levels": conf_levels,
        "primary_confidence_level": primary_conf,
        "cal_config": cal_cfg,
    }
    joblib.dump(bundle, bundle_out)

    loaded = joblib.load(bundle_out)
    sample_raw = role_data["test"]["raw_pd"][:20]
    va_reload, _, _, _ = apply_venn_abers(loaded["venn_abers"], sample_raw)
    _, pis_reload = loaded["conformal_classifier"].predict_set(va_reload.reshape(-1, 1))
    pis_reload_arr = np.asarray(pis_reload, dtype=bool)
    if pis_reload_arr.ndim == 2:
        pis_reload_arr = pis_reload_arr[:, :, None]
    reload_ok = bool(
        np.allclose(va_reload, role_data["test"]["va_pd"][:20], atol=1e-12)
        and np.array_equal(pis_reload_arr, role_data["test"]["y_pis"][:20])
    )
    if not reload_ok:
        raise RuntimeError("Saved calibration_bundle.joblib failed reload consistency check.")

    report: dict[str, Any] = {
        "module_name": "stage1_venn_abers_conformal_router",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_predictions": str(preds_path),
        "cal_split_sizes": {
            "cal_va_venn_abers_fit": cal_va_df.height,
            "cal_cp_conformalize": cal_cp_df.height,
            "cal_va_default_rate": round(float(cal_va_df[target_col].mean()), 6),
            "cal_cp_default_rate": round(float(cal_cp_df[target_col].mean()), 6),
        },
        "confidence_levels": conf_levels,
        "primary_confidence_level": primary_conf,
        "conformal_conformity_score": conf_score,
        "log_loss": ll_metrics,
        "calibration_metrics": {
            "val_raw": val_raw_metrics,
            "val_va": val_va_metrics,
            "test_raw": test_raw_metrics,
            "test_va": test_va_metrics,
        },
        "p0_p1_width_test": width_stats_test,
        "conformal_summary": conformal_summary,
        "bundle_reload_check": "PASS",
        "auc_delta_test_va_minus_raw": round(
            float(test_va_metrics["discrimination"]["roc_auc"])
            - float(test_raw_metrics["discrimination"]["roc_auc"]),
            6,
        ),
    }

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(track_cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(track_cfg["experiment_name"])

    with mlflow.start_run(run_name="stage1_va_conformal_router") as run:
        mlflow.log_params(
            {
                "calibrator": "mapie_venn_abers",
                "conformal_method": f"split_conformal_{conf_score}",
                "venn_abers_share": va_share,
                "cal_split_seed": cal_seed,
                "cal_va_rows": cal_va_df.height,
                "cal_cp_rows": cal_cp_df.height,
                "primary_confidence_level": primary_conf,
                "confidence_levels": str(conf_levels),
            }
        )
        mlflow.log_metrics(
            {
                "test_raw_auc": test_raw_metrics["discrimination"]["roc_auc"],
                "test_va_auc": test_va_metrics["discrimination"]["roc_auc"],
                "test_raw_log_loss": ll_metrics["test_raw"],
                "test_va_log_loss": ll_metrics["test_va"],
                "test_raw_brier": test_raw_metrics["calibration"]["brier_score"],
                "test_va_brier": test_va_metrics["calibration"]["brier_score"],
                "test_raw_ece": test_raw_metrics["calibration"]["ece_10bin"],
                "test_va_ece": test_va_metrics["calibration"]["ece_10bin"],
                "test_raw_oe_ratio": test_raw_metrics["calibration"]["oe_ratio"],
                "test_va_oe_ratio": test_va_metrics["calibration"]["oe_ratio"],
                "test_va_psi": test_va_metrics["stability"]["psi_vs_train"],
                "test_va_width_mean": width_stats_test["mean"],
            }
        )
        for lv in conf_levels:
            key = str(int(round(lv * 100)))
            cs = conformal_summary["test"][key]
            mlflow.log_metrics(
                {
                    f"test_cp{key}_coverage": cs["empirical_coverage"],
                    f"test_cp{key}_cov_class0": cs["coverage_class_0"],
                    f"test_cp{key}_cov_class1": cs["coverage_class_1"],
                    f"test_cp{key}_avg_set_size": cs["avg_set_size"],
                    f"test_cp{key}_auto_approve_share": cs["actions"]["AUTO_APPROVE"]["share"],
                    f"test_cp{key}_human_review_share": cs["actions"]["HUMAN_REVIEW"]["share"],
                    f"test_cp{key}_auto_decline_share": cs["actions"]["AUTO_DECLINE"]["share"],
                }
            )
            aa_dr = cs["actions"]["AUTO_APPROVE"]["default_rate"]
            if aa_dr is not None:
                mlflow.log_metric(f"test_cp{key}_auto_approve_dr", aa_dr)

        for art in (comp_out, routing_out, plot_out, report_out, bundle_out):
            mlflow.log_artifact(str(art))
        report["mlflow_run_id"] = str(run.info.run_id)

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "mlflow_run_id": report["mlflow_run_id"],
        "bundle_reload_check": report["bundle_reload_check"],
        "cal_split_sizes": report["cal_split_sizes"],
        "auc_delta_test_va_minus_raw": report["auc_delta_test_va_minus_raw"],
        "p0_p1_width_test": width_stats_test,
        "test_calibration_comparison": [r for r in cal_comp_rows if r["split"] == "test"],
        "test_conformal_routing": conformal_summary["test"],
    }


if __name__ == "__main__":
    print(json.dumps(run_stage1_calibration(), indent=2))