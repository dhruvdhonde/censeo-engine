from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import polars as pl
import yaml
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from censeo.models.gbdt_champion import build_feature_matrix, extract_positive_proba
from censeo.monitoring.validation_suite import compute_ece, compute_ks
from censeo.risk_math.calibration import (
    apply_platt,
    fit_mondrian_thresholds,
    predict_mondrian_sets,
    to_logit_2d,
)


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_round(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, digits)


def _sel_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(selection_rate(y_true, y_pred, pos_label=1))


def _good_tpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(true_positive_rate(y_true, y_pred, pos_label=1))


def _bad_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(false_positive_rate(y_true, y_pred, pos_label=1))


def add_age_band_column(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col("person_age").is_null())
        .then(pl.lit("MISSING"))
        .when(pl.col("person_age") <= 25)
        .then(pl.lit("18-25"))
        .when(pl.col("person_age") <= 35)
        .then(pl.lit("26-35"))
        .when(pl.col("person_age") <= 50)
        .then(pl.lit("36-50"))
        .otherwise(pl.lit("51+"))
        .alias("age_band")
    )


def evaluate_slice_fairness(
    *,
    stage_label: str,
    slice_name: str,
    groups: np.ndarray,
    y_true_bad: np.ndarray,
    y_pred_favorable: np.ndarray,
    cal_pd: np.ndarray,
    min_group_size: int,
    dir_min: float,
    eo_amber: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    y_good = (1 - y_true_bad).astype(np.int64)
    y_fav = y_pred_favorable.astype(np.int64)
    grp_arr = np.asarray(groups, dtype=object)

    mf = MetricFrame(
        metrics={
            "approval_rate": _sel_rate,
            "good_tpr": _good_tpr,
            "bad_fpr": _bad_fpr,
        },
        y_true=y_good,
        y_pred=y_fav,
        sensitive_features=grp_arr,
    )
    by_grp = mf.by_group

    rows: list[dict[str, Any]] = []
    adequate_groups: set[str] = set()
    for grp_val in sorted(by_grp.index.tolist(), key=lambda x: str(x)):
        g_str = str(grp_val)
        mask = grp_arr == grp_val
        cnt = int(mask.sum())
        obs_bad = float(y_true_bad[mask].mean())
        mean_pd = float(cal_pd[mask].mean())
        oe_ratio = (obs_bad / mean_pd) if mean_pd > 0.0 else None
        auc_val = (
            float(roc_auc_score(y_true_bad[mask], cal_pd[mask]))
            if np.unique(y_true_bad[mask]).size == 2
            else None
        )
        small_flag = cnt < min_group_size
        if not small_flag:
            adequate_groups.add(g_str)

        rows.append(
            {
                "stage": stage_label,
                "slice": slice_name,
                "group": g_str,
                "row_count": cnt,
                "small_sample_flag": small_flag,
                "observed_bad_rate": safe_round(obs_bad),
                "mean_calibrated_pd": safe_round(mean_pd),
                "oe_ratio": safe_round(oe_ratio),
                "group_auc": safe_round(auc_val),
                "favorable_rate": safe_round(by_grp.loc[grp_val, "approval_rate"]),
                "good_borrower_tpr": safe_round(by_grp.loc[grp_val, "good_tpr"]),
                "bad_borrower_fpr": safe_round(by_grp.loc[grp_val, "bad_fpr"]),
            }
        )

    keep_mask = np.array([str(g) in adequate_groups for g in grp_arr], dtype=bool)
    if len(adequate_groups) >= 2 and int(keep_mask.sum()) > 0:
        dp_diff = safe_round(
            demographic_parity_difference(
                y_good[keep_mask], y_fav[keep_mask], sensitive_features=grp_arr[keep_mask]
            )
        )
        dp_ratio = safe_round(
            demographic_parity_ratio(
                y_good[keep_mask], y_fav[keep_mask], sensitive_features=grp_arr[keep_mask]
            )
        )
        eo_diff = safe_round(
            equalized_odds_difference(
                y_good[keep_mask], y_fav[keep_mask], sensitive_features=grp_arr[keep_mask]
            )
        )
        if dp_ratio is None:
            status = "INDETERMINATE"
        elif dp_ratio < dir_min or (eo_diff is not None and eo_diff > eo_amber):
            status = "FLAG_REVIEW"
        else:
            status = "GREEN"
    else:
        dp_diff = None
        dp_ratio = None
        eo_diff = None
        status = "INSUFFICIENT_GROUPS"

    summary = {
        "stage": stage_label,
        "slice": slice_name,
        "adequate_groups_count": len(adequate_groups),
        "adequate_groups": sorted(adequate_groups),
        "excluded_small_groups": sorted(set(str(x) for x in by_grp.index.tolist()) - adequate_groups),
        "dp_difference": dp_diff,
        "disparate_impact_ratio": dp_ratio,
        "eo_difference": eo_diff,
        "status": status,
    }
    return rows, summary


def compute_age_proxy_correlations(
    train_df: pl.DataFrame,
    numeric_features: list[str],
    age_col: str,
    threshold: float,
) -> list[dict[str, Any]]:
    age_vals = train_df[age_col].cast(pl.Float64).to_numpy()
    rows: list[dict[str, Any]] = []
    for col in numeric_features:
        if col == age_col:
            continue
        feat_vals = train_df[col].cast(pl.Float64).to_numpy()
        valid = np.isfinite(age_vals) & np.isfinite(feat_vals)
        if int(valid.sum()) < 30:
            continue
        if np.std(feat_vals[valid]) == 0.0:
            corr = 0.0
        else:
            corr = float(spearmanr(age_vals[valid], feat_vals[valid]).statistic)
        abs_corr = abs(corr) if math.isfinite(corr) else 0.0
        rows.append(
            {
                "feature": col,
                "spearman_rho_vs_age": safe_round(corr),
                "abs_spearman_rho": safe_round(abs_corr),
                "proxy_flag": abs_corr >= threshold,
                "n_valid_train": int(valid.sum()),
            }
        )
    rows.sort(key=lambda r: (r["abs_spearman_rho"] or 0.0), reverse=True)
    return rows


def run_age_ablation_variant(
    label: str,
    joined: pl.DataFrame,
    drop_cols: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
    lgb_cfg: dict[str, Any],
    cal_cfg: dict[str, Any],
    fair_cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    num_keep = [c for c in numeric_features if c not in drop_cols]
    cat_keep = [c for c in categorical_features if c not in drop_cols]
    all_keep = num_keep + cat_keep

    train_df = joined.filter(pl.col("split") == "train")
    cat_levels = {
        c: train_df[c].cast(pl.String).fill_null("MISSING").unique().sort().to_list()
        for c in cat_keep
    }
    monotone_map = {k: int(v) for k, v in lgb_cfg["monotone_constraints"].items()}
    mono_vec = [int(monotone_map.get(c, 0)) for c in all_keep]

    role_dfs = {
        "train": train_df,
        "val": joined.filter(pl.col("split") == "val"),
        "cal_va": joined.filter(pl.col("cal_role") == "cal_va"),
        "cal_cp": joined.filter(pl.col("cal_role") == "cal_cp"),
        "test": joined.filter(pl.col("split") == "test"),
    }

    xs = {k: build_feature_matrix(v, num_keep, cat_keep, cat_levels) for k, v in role_dfs.items()}
    ys = {k: v["loan_status"].to_numpy().astype(np.int64) for k, v in role_dfs.items()}

    model = lgb.LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=int(lgb_cfg["n_estimators"]),
        learning_rate=float(lgb_cfg["learning_rate"]),
        num_leaves=int(lgb_cfg["num_leaves"]),
        max_depth=int(lgb_cfg["max_depth"]),
        min_child_samples=int(lgb_cfg["min_child_samples"]),
        subsample=float(lgb_cfg["subsample"]),
        subsample_freq=int(lgb_cfg["subsample_freq"]),
        colsample_bytree=float(lgb_cfg["colsample_bytree"]),
        reg_alpha=float(lgb_cfg["reg_alpha"]),
        reg_lambda=float(lgb_cfg["reg_lambda"]),
        random_state=int(lgb_cfg["random_state"]),
        n_jobs=4,
        force_col_wise=True,
        verbosity=-1,
        monotone_constraints=mono_vec,
        monotone_constraints_method=str(lgb_cfg["monotone_constraints_method"]),
    )
    model.fit(
        xs["train"],
        ys["train"],
        eval_X=xs["val"],
        eval_y=ys["val"],
        eval_metric="binary_logloss",
        categorical_feature=cat_keep,
        callbacks=[
            lgb.early_stopping(int(lgb_cfg["early_stopping_rounds"]), first_metric_only=True, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )

    p_cal_va = extract_positive_proba(model, xs["cal_va"])
    p_cal_cp = extract_positive_proba(model, xs["cal_cp"])
    p_test_raw = extract_positive_proba(model, xs["test"])

    platt = LogisticRegression(alpha=float(cal_cfg.get("platt_alpha", 0.01)), solver="lbfgs")
    platt.fit(to_logit_2d(p_cal_va), ys["cal_va"])
    p_cp_cal = apply_platt(platt, p_cal_cp)
    p_test_cal = apply_platt(platt, p_test_raw)

    prim_name = str(cal_cfg["primary_mondrian_profile"])
    prof = next(p for p in cal_cfg["mondrian_profiles"] if str(p["name"]) == prim_name)
    thr = fit_mondrian_thresholds(
        p_cp_cal, ys["cal_cp"], float(prof["cov_class_1"]), float(prof["cov_class_0"])
    )
    pis = predict_mondrian_sets(p_test_cal, thr)
    aa_mask = pis[:, 0] & (~pis[:, 1])

    y_test = ys["test"]
    age_groups = role_dfs["test"]["age_band"].to_numpy()
    grp_rows, age_fair = evaluate_slice_fairness(
        stage_label=f"ablation_{label}",
        slice_name="age_band",
        groups=age_groups,
        y_true_bad=y_test,
        y_pred_favorable=aa_mask.astype(np.int64),
        cal_pd=p_test_cal,
        min_group_size=int(fair_cfg["min_group_size"]),
        dir_min=float(fair_cfg["disparate_impact_min_ratio"]),
        eo_amber=float(fair_cfg["eo_diff_amber_threshold"]),
    )

    auc = float(roc_auc_score(y_test, p_test_cal))
    summary = {
        "variant": label,
        "feature_count": len(all_keep),
        "dropped_columns": drop_cols,
        "test_auc": safe_round(auc),
        "test_gini": safe_round(2.0 * auc - 1.0),
        "test_ks": safe_round(compute_ks(y_test, p_test_cal)),
        "test_brier": safe_round(brier_score_loss(y_test, p_test_cal)),
        "test_ece": safe_round(compute_ece(y_test, p_test_cal, n_bins=10)),
        "auto_approve_share": safe_round(float(aa_mask.mean())),
        "auto_approve_bad_rate": safe_round(float(y_test[aa_mask].mean())) if aa_mask.any() else None,
        "age_dir_ratio": age_fair["disparate_impact_ratio"],
        "age_eo_diff": age_fair["eo_difference"],
        "age_status": age_fair["status"],
    }
    return summary, grp_rows


def save_fairness_plot(
    slice_df: pd.DataFrame,
    proxy_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))

    age_order = ["18-25", "26-35", "36-50", "51+"]
    x = np.arange(len(age_order))
    w = 0.25
    for i, (stage_key, label, color) in enumerate(
        [
            ("model_auto_approve", "Model AA", "#1f4e78"),
            ("final_auto_approve", "Final Policy AA", "#2e8b57"),
            ("ablation_no_age_and_derived", "Age-Blind AA", "#d99b00"),
        ]
    ):
        sub = slice_df[(slice_df["slice"] == "age_band") & (slice_df["stage"] == stage_key)]
        vals = [
            float(sub.loc[sub["group"] == g, "favorable_rate"].iloc[0]) * 100.0
            if (sub["group"] == g).any()
            else 0.0
            for g in age_order
        ]
        axes[0].bar(x + (i - 1) * w, vals, w, label=label, color=color)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(age_order, fontsize=8.5)
    axes[0].set_ylabel("Auto-Approval Rate (%)")
    axes[0].set_title("Test Approval Rate by Age Band (51+ n=43)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)

    home_sub = slice_df[
        (slice_df["slice"] == "person_home_ownership") & (slice_df["stage"] == "final_auto_approve")
    ].sort_values("row_count", ascending=False)
    xh = np.arange(len(home_sub))
    bars = axes[1].bar(xh, home_sub["favorable_rate"] * 100.0, width=0.55, color="#3b6e8c")
    for bar, (_, r) in zip(bars, home_sub.iterrows()):
        h = bar.get_height()
        oe = f"{r['oe_ratio']:.2f}" if pd.notna(r["oe_ratio"]) else "n/a"
        flag = "*" if r["small_sample_flag"] else ""
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.0,
            f"{h:.1f}%\nO/E {oe}{flag}",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )
    axes[1].set_xticks(xh)
    axes[1].set_xticklabels(home_sub["group"], fontsize=8.5)
    axes[1].set_ylim(0, 95)
    axes[1].set_ylabel("Final Auto-Approval Rate (%)")
    axes[1].set_title("Home Ownership Approval & Calibration (*n<100)")
    axes[1].grid(axis="y", alpha=0.25)

    p_top = proxy_rows[:10][::-1]
    p_cols = ["#c0392b" if r["proxy_flag"] else "#5f7a8a" for r in p_top]
    axes[2].barh([r["feature"] for r in p_top], [r["abs_spearman_rho"] for r in p_top], color=p_cols)
    axes[2].axvline(0.30, color="#c0392b", linestyle="--", linewidth=1.2, label="Flag = 0.30")
    axes[2].set_xlabel("|Spearman rho| vs. person_age (Train)")
    axes[2].set_title("Age-Proxy Correlation Audit")
    axes[2].legend(fontsize=7.5)
    axes[2].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_stage1_fairness_audit(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    feat_cfg = cfg["features"]
    lgb_cfg = cfg["lgbm"]
    cal_cfg = cfg["calibration"]
    pol_cfg = cfg["policy"]
    fair_cfg = cfg["fairness"]
    track_cfg = cfg["tracking"]

    out_dir = Path(fair_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with Path(feat_cfg["contract_json"]).open("r", encoding="utf-8") as f:
        contract = json.load(f)

    numeric_features: list[str] = list(contract["numeric_features"])
    categorical_features: list[str] = list(contract["categorical_features"])
    all_features = numeric_features + categorical_features

    feat_df = pl.read_parquet(feat_cfg["output_parquet"]).select(["row_id", *all_features])
    cal_df = pl.read_parquet(Path(cal_cfg["output_dir"]) / "stage1_calibrated_predictions.parquet").select(
        ["row_id", "cal_role"]
    )
    pol_df = pl.read_parquet(Path(pol_cfg["output_dir"]) / "stage1_policy_decisions.parquet").select(
        [
            "row_id",
            "split",
            "loan_status",
            "calibrated_pd",
            "model_action",
            "final_decision",
        ]
    )

    joined = (
        pol_df.join(cal_df, on="row_id", how="inner")
        .join(feat_df, on="row_id", how="inner")
        .sort("row_id")
    )
    if joined.height != pol_df.height:
        raise ValueError("Row count mismatch while assembling fairness audit dataframe.")
    joined = add_age_band_column(joined)

    train_df = joined.filter(pl.col("split") == "train")
    test_df = joined.filter(pl.col("split") == "test")

    y_test_bad = test_df["loan_status"].to_numpy().astype(np.int64)
    cal_pd_test = test_df["calibrated_pd"].to_numpy().astype(np.float64)
    model_act = test_df["model_action"].to_numpy()
    final_act = test_df["final_decision"].to_numpy()

    decision_views = {
        "model_auto_approve": (model_act == "AUTO_APPROVE").astype(np.int64),
        "model_not_declined": (model_act != "AUTO_DECLINE").astype(np.int64),
        "final_auto_approve": (final_act == "AUTO_APPROVE").astype(np.int64),
        "final_not_declined": (final_act != "AUTO_DECLINE").astype(np.int64),
    }

    min_grp = int(fair_cfg["min_group_size"])
    dir_min = float(fair_cfg["disparate_impact_min_ratio"])
    eo_amber = float(fair_cfg["eo_diff_amber_threshold"])

    all_slice_rows: list[dict[str, Any]] = []
    disparity_summaries: list[dict[str, Any]] = []

    for slice_name in list(fair_cfg["sensitive_slices"]):
        grp_vals = test_df[slice_name].cast(pl.String).fill_null("MISSING").to_numpy()
        for stage_label, y_fav in decision_views.items():
            rows, summ = evaluate_slice_fairness(
                stage_label=stage_label,
                slice_name=slice_name,
                groups=grp_vals,
                y_true_bad=y_test_bad,
                y_pred_favorable=y_fav,
                cal_pd=cal_pd_test,
                min_group_size=min_grp,
                dir_min=dir_min,
                eo_amber=eo_amber,
            )
            all_slice_rows.extend(rows)
            disparity_summaries.append(summ)

    proxy_rows = compute_age_proxy_correlations(
        train_df,
        numeric_features,
        str(fair_cfg["age_direct_column"]),
        float(fair_cfg["proxy_corr_flag_threshold"]),
    )

    champ_auc = float(roc_auc_score(y_test_bad, cal_pd_test))
    champ_age_final = next(
        s for s in disparity_summaries if s["slice"] == "age_band" and s["stage"] == "final_auto_approve"
    )
    champ_age_model = next(
        s for s in disparity_summaries if s["slice"] == "age_band" and s["stage"] == "model_auto_approve"
    )
    champion_ablation_row = {
        "variant": "champion_with_age",
        "feature_count": len(all_features),
        "dropped_columns": [],
        "test_auc": safe_round(champ_auc),
        "test_gini": safe_round(2.0 * champ_auc - 1.0),
        "test_ks": safe_round(compute_ks(y_test_bad, cal_pd_test)),
        "test_brier": safe_round(brier_score_loss(y_test_bad, cal_pd_test)),
        "test_ece": safe_round(compute_ece(y_test_bad, cal_pd_test, n_bins=10)),
        "auto_approve_share": safe_round(float(decision_views["model_auto_approve"].mean())),
        "auto_approve_bad_rate": safe_round(
            float(y_test_bad[decision_views["model_auto_approve"] == 1].mean())
        ),
        "age_dir_ratio": champ_age_model["disparate_impact_ratio"],
        "age_eo_diff": champ_age_model["eo_difference"],
        "age_status": champ_age_model["status"],
    }

    abl_no_direct, abl_rows_1 = run_age_ablation_variant(
        "no_direct_age",
        joined,
        [str(fair_cfg["age_direct_column"])],
        numeric_features,
        categorical_features,
        lgb_cfg,
        cal_cfg,
        fair_cfg,
    )
    abl_no_any_age, abl_rows_2 = run_age_ablation_variant(
        "no_age_and_derived",
        joined,
        list(fair_cfg["age_derived_columns"]),
        numeric_features,
        categorical_features,
        lgb_cfg,
        cal_cfg,
        fair_cfg,
    )
    all_slice_rows.extend(abl_rows_1)
    all_slice_rows.extend(abl_rows_2)
    ablation_rows = [champion_ablation_row, abl_no_direct, abl_no_any_age]

    slice_df = pd.DataFrame(all_slice_rows)
    disp_df = pd.DataFrame(disparity_summaries)
    proxy_df = pd.DataFrame(proxy_rows)
    ablation_df = pd.DataFrame(ablation_rows)

    slice_out = out_dir / "fairness_slice_metrics_test.csv"
    disp_out = out_dir / "fairness_disparity_summary_test.csv"
    proxy_out = out_dir / "age_proxy_correlations_train.csv"
    abl_out = out_dir / "age_ablation_comparison.csv"
    plot_out = out_dir / "fairness_diagnostics.png"
    report_out = out_dir / "validation_report.json"

    slice_df.to_csv(slice_out, index=False)
    disp_df.to_csv(disp_out, index=False)
    proxy_df.to_csv(proxy_out, index=False)
    ablation_df.to_csv(abl_out, index=False)
    save_fairness_plot(slice_df, proxy_rows, plot_out)

    flagged_proxies = [r["feature"] for r in proxy_rows if r["proxy_flag"]]
    report: dict[str, Any] = {
        "module_name": "stage1_fairlearn_bias_audit",
        "assumptions_label": str(fair_cfg["assumptions_label"]),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "governance_note": (
            "Dataset contains no race, gender, caste, or religion columns; audit covers "
            "age_band, person_home_ownership, and loan_intent. Groups with n < min_group_size "
            "are reported transparently and excluded from automated ratio gating."
        ),
        "test_rows": test_df.height,
        "min_group_size": min_grp,
        "disparate_impact_min_ratio": dir_min,
        "headline_age_final_auto_approve": champ_age_final,
        "headline_age_model_auto_approve": champ_age_model,
        "disparity_summary_test": disparity_summaries,
        "flagged_age_proxies_train": flagged_proxies,
        "top_5_age_proxy_correlations": proxy_rows[:5],
        "age_ablation_comparison": ablation_rows,
    }

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(track_cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(track_cfg["experiment_name"])

    with mlflow.start_run(run_name="stage1_fairlearn_bias_audit") as run:
        mlflow.log_params(
            {
                "min_group_size": min_grp,
                "disparate_impact_min_ratio": dir_min,
                "eo_diff_amber_threshold": eo_amber,
                "flagged_age_proxy_count": len(flagged_proxies),
            }
        )
        if champ_age_final["disparate_impact_ratio"] is not None:
            mlflow.log_metric("test_age_final_aa_dir", champ_age_final["disparate_impact_ratio"])
        if champ_age_final["eo_difference"] is not None:
            mlflow.log_metric("test_age_final_aa_eo_diff", champ_age_final["eo_difference"])
        if abl_no_any_age["test_auc"] is not None:
            mlflow.log_metric("ablation_no_age_test_auc", abl_no_any_age["test_auc"])
        if abl_no_any_age["age_dir_ratio"] is not None:
            mlflow.log_metric("ablation_no_age_aa_dir", abl_no_any_age["age_dir_ratio"])
        for art in (slice_out, disp_out, proxy_out, abl_out, plot_out, report_out):
            mlflow.log_artifact(str(art))
        report["mlflow_run_id"] = str(run.info.run_id)

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    print(json.dumps(run_stage1_fairness_audit(), indent=2))