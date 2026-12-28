from __future__ import annotations

import json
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
from sklearn.metrics import roc_curve

from censeo.monitoring.validation_suite import evaluate_predictions


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_feature_matrix(
    df: pl.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    cat_levels: dict[str, list[str]],
) -> pd.DataFrame:
    data: dict[str, Any] = {}
    for col in numeric_features:
        data[col] = df[col].cast(pl.Float64).to_numpy()
    for col in categorical_features:
        raw_vals = df[col].cast(pl.String).fill_null("MISSING").to_list()
        data[col] = pd.Categorical(raw_vals, categories=cat_levels[col])
    return pd.DataFrame(data)


def extract_positive_proba(model: lgb.LGBMClassifier, X: pd.DataFrame) -> np.ndarray:
    probs = model.predict_proba(X)
    if probs.ndim != 2 or probs.shape[1] != 2:
        raise ValueError(f"Expected binary probabilities shape (n, 2), got {probs.shape}.")
    matches = np.flatnonzero(model.classes_ == 1)
    if matches.size != 1:
        raise ValueError(f"Could not uniquely locate class 1 in {model.classes_}.")
    return np.asarray(probs[:, int(matches[0])], dtype=np.float64)


def verify_monotonicity(
    model: lgb.LGBMClassifier,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    numeric_features: list[str],
    monotone_map: dict[str, int],
    *,
    sample_rows: int = 100,
    grid_points: int = 25,
    tol: float = 1e-9,
) -> dict[str, Any]:
    n_sample = min(sample_rows, len(X_test))
    base = X_test.iloc[:n_sample].copy()
    per_feature: dict[str, dict[str, Any]] = {}
    total_violations = 0

    for col in numeric_features:
        sign = int(monotone_map.get(col, 0))
        if sign == 0:
            continue
        vals = X_train[col].dropna().to_numpy(dtype=np.float64)
        if vals.size < 2:
            continue
        grid = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, grid_points)))
        if grid.size < 2:
            continue

        frame = base.copy()
        frame[col] = np.full(n_sample, grid[0], dtype=np.float64)
        prev_preds = extract_positive_proba(model, frame)

        feat_violations = 0
        max_bad_step = 0.0
        for val in grid[1:]:
            frame[col] = np.full(n_sample, val, dtype=np.float64)
            curr_preds = extract_positive_proba(model, frame)
            diffs = curr_preds - prev_preds
            if sign == 1:
                bad = diffs < -tol
                if np.any(bad):
                    feat_violations += int(np.sum(bad))
                    max_bad_step = max(max_bad_step, float(np.max(-diffs[bad])))
            else:
                bad = diffs > tol
                if np.any(bad):
                    feat_violations += int(np.sum(bad))
                    max_bad_step = max(max_bad_step, float(np.max(diffs[bad])))
            prev_preds = curr_preds

        total_violations += feat_violations
        per_feature[col] = {
            "constraint": sign,
            "grid_steps_tested": int(grid.size - 1),
            "violation_count": feat_violations,
            "max_violation_magnitude": round(max_bad_step, 10),
        }

    return {
        "sample_rows": int(n_sample),
        "total_violations": int(total_violations),
        "status": "PASS" if total_violations == 0 else "FAIL",
        "per_feature": per_feature,
    }


def save_diagnostic_plots(
    y_test: np.ndarray,
    p_mono: np.ndarray,
    p_unconst: np.ndarray,
    importance_df: pd.DataFrame,
    scorecard_auc: float | None,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    fpr_m, tpr_m, _ = roc_curve(y_test, p_mono)
    fpr_u, tpr_u, _ = roc_curve(y_test, p_unconst)
    axes[0].plot(fpr_m, tpr_m, linewidth=2, label="LightGBM Monotonic")
    axes[0].plot(fpr_u, tpr_u, linewidth=1.6, linestyle="--", label="LightGBM Unconstrained")
    axes[0].plot([0, 1], [0, 1], ":", linewidth=1, color="gray", label="Random")
    sc_note = f" (WoE Ref AUC: {scorecard_auc:.4f})" if scorecard_auc is not None else ""
    axes[0].set_title(f"Test ROC Curve{sc_note}")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    for label, probs, style in (
        ("Monotonic", p_mono, "o-"),
        ("Unconstrained", p_unconst, "s--"),
    ):
        order = np.argsort(probs, kind="mergesort")
        chunks_y = np.array_split(y_test[order], 10)
        chunks_p = np.array_split(probs[order], 10)
        mean_pred = [float(cp.mean()) for cp in chunks_p if cp.size > 0]
        obs_rate = [float(cy.mean()) for cy in chunks_y if cy.size > 0]
        axes[1].plot(mean_pred, obs_rate, style, linewidth=1.8, markersize=4.5, label=label)

    max_lim = max(float(p_mono.max()), float(p_unconst.max()), 0.5)
    axes[1].plot([0, min(max_lim * 1.05, 1.0)], [0, min(max_lim * 1.05, 1.0)], ":", color="gray")
    axes[1].set_title("Test Calibration (10 Quantile Bins)")
    axes[1].set_xlabel("Mean Predicted PD")
    axes[1].set_ylabel("Observed Default Rate")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    top_imp = importance_df.head(12).iloc[::-1]
    axes[2].barh(top_imp["feature"], top_imp["gain_importance"])
    axes[2].set_title("Top 12 Features (Monotonic Gain)")
    axes[2].set_xlabel("Total Split Gain")
    axes[2].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_lgbm_variant(
    run_name: str,
    model_name: str,
    splits_x: dict[str, pd.DataFrame],
    splits_y: dict[str, np.ndarray],
    all_features: list[str],
    categorical_features: list[str],
    lgb_cfg: dict[str, Any],
    *,
    monotone_constraints: list[int] | None,
    use_advanced_method: bool,
) -> tuple[lgb.LGBMClassifier, dict[str, np.ndarray], dict[str, Any]]:
    params: dict[str, Any] = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": int(lgb_cfg["n_estimators"]),
        "learning_rate": float(lgb_cfg["learning_rate"]),
        "num_leaves": int(lgb_cfg["num_leaves"]),
        "max_depth": int(lgb_cfg["max_depth"]),
        "min_child_samples": int(lgb_cfg["min_child_samples"]),
        "subsample": float(lgb_cfg["subsample"]),
        "subsample_freq": int(lgb_cfg["subsample_freq"]),
        "colsample_bytree": float(lgb_cfg["colsample_bytree"]),
        "reg_alpha": float(lgb_cfg["reg_alpha"]),
        "reg_lambda": float(lgb_cfg["reg_lambda"]),
        "random_state": int(lgb_cfg["random_state"]),
        "n_jobs": 4,
        "force_col_wise": True,
        "verbosity": -1,
    }
    if monotone_constraints is not None:
        params["monotone_constraints"] = monotone_constraints
        if use_advanced_method:
            params["monotone_constraints_method"] = str(
                lgb_cfg.get("monotone_constraints_method", "intermediate")
            )

    model = lgb.LGBMClassifier(**params)
    model.fit(
        splits_x["train"],
        splits_y["train"],
        eval_X=splits_x["val"],
        eval_y=splits_y["val"],
        eval_metric="binary_logloss",
        categorical_feature=categorical_features,
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=int(lgb_cfg["early_stopping_rounds"]),
                first_metric_only=True,
                verbose=False,
            ),
            lgb.log_evaluation(period=0),
        ],
    )

    probs = {name: extract_positive_proba(model, splits_x[name]) for name in ("train", "val", "cal", "test")}
    train_metrics = evaluate_predictions(splits_y["train"], probs["train"])
    train_gini = float(train_metrics["discrimination"]["gini"])
    metrics = {
        "train": train_metrics,
        "val": evaluate_predictions(
            splits_y["val"], probs["val"], expected_probs=probs["train"], reference_gini=train_gini
        ),
        "cal": evaluate_predictions(
            splits_y["cal"], probs["cal"], expected_probs=probs["train"], reference_gini=train_gini
        ),
        "test": evaluate_predictions(
            splits_y["test"], probs["test"], expected_probs=probs["train"], reference_gini=train_gini
        ),
    }

    best_iter = (
        int(model.best_iteration_)
        if model.best_iteration_ is not None and model.best_iteration_ > 0
        else int(lgb_cfg["n_estimators"])
    )

    report: dict[str, Any] = {
        "run_name": run_name,
        "model_name": model_name,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "best_iteration": best_iter,
        "feature_count": len(all_features),
        "monotone_enabled": monotone_constraints is not None,
        "metrics": metrics,
    }
    return model, probs, report


def extract_comparison_row(label: str, report: dict[str, Any]) -> dict[str, Any]:
    tm = report["metrics"]["test"]
    return {
        "model": label,
        "roc_auc": tm["discrimination"]["roc_auc"],
        "gini": tm["discrimination"]["gini"],
        "ks": tm["discrimination"]["ks"],
        "gini_drop_vs_train": tm["discrimination"]["gini_drop_vs_train"],
        "brier": tm["calibration"]["brier_score"],
        "oe_ratio": tm["calibration"]["oe_ratio"],
        "ece_10bin": tm["calibration"]["ece_10bin"],
        "decile_reversals": tm["rank_ordering"]["decile_reversals"],
        "psi_vs_train": tm["stability"]["psi_vs_train"],
        "disc_status": tm["discrimination"]["status"],
        "cal_status": tm["calibration"]["status"],
        "rank_status": tm["rank_ordering"]["status"],
        "stab_status": tm["stability"]["status"],
    }


def run_stage1_gbdt(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    feat_cfg = cfg["features"]
    track_cfg = cfg["tracking"]
    sc_cfg = cfg["scorecard"]
    lgb_cfg = cfg["lgbm"]

    features_path = Path(feat_cfg["output_parquet"])
    contract_path = Path(feat_cfg["contract_json"])
    out_dir = Path(lgb_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not features_path.exists() or not contract_path.exists():
        raise FileNotFoundError("Run Stage 1 feature pipeline before LightGBM training.")

    with contract_path.open("r", encoding="utf-8") as f:
        contract = json.load(f)

    target_col: str = contract["target_col"]
    id_col: str = contract["id_col"]
    split_col: str = contract["split_col"]
    numeric_features: list[str] = contract["numeric_features"]
    categorical_features: list[str] = contract["categorical_features"]
    all_features = numeric_features + categorical_features

    df = pl.read_parquet(features_path)
    train_df = df.filter(pl.col(split_col) == "train")
    if train_df.height == 0:
        raise ValueError("Train split is empty.")

    cat_levels: dict[str, list[str]] = {}
    for col in categorical_features:
        vals = train_df[col].cast(pl.String).fill_null("MISSING").unique().sort().to_list()
        cat_levels[col] = vals

    splits_x: dict[str, pd.DataFrame] = {}
    splits_y: dict[str, np.ndarray] = {}
    splits_ids: dict[str, np.ndarray] = {}
    for name in ("train", "val", "cal", "test"):
        sub = df.filter(pl.col(split_col) == name)
        if sub.height == 0:
            raise ValueError(f"Split '{name}' is empty.")
        splits_x[name] = build_feature_matrix(sub, numeric_features, categorical_features, cat_levels)
        splits_y[name] = sub[target_col].to_numpy().astype(np.int64)
        splits_ids[name] = sub[id_col].to_numpy()

    monotone_map: dict[str, int] = {
        k: int(v) for k, v in lgb_cfg["monotone_constraints"].items()
    }
    monotone_vec: list[int] = []
    for col in all_features:
        sign = int(monotone_map.get(col, 0))
        if col in categorical_features and sign != 0:
            raise ValueError(f"Categorical feature '{col}' cannot have non-zero monotone constraint.")
        if sign not in (-1, 0, 1):
            raise ValueError(f"Invalid monotone constraint {sign} for '{col}'.")
        monotone_vec.append(sign)

    unconst_model, unconst_probs, unconst_report = train_lgbm_variant(
        run_name="stage1_lgbm_unconstrained_ref",
        model_name="lightgbm_unconstrained_stage1",
        splits_x=splits_x,
        splits_y=splits_y,
        all_features=all_features,
        categorical_features=categorical_features,
        lgb_cfg=lgb_cfg,
        monotone_constraints=None,
        use_advanced_method=False,
    )

    mono_model, mono_probs, mono_report = train_lgbm_variant(
        run_name="stage1_lgbm_monotonic_champion",
        model_name="lightgbm_monotonic_champion_stage1",
        splits_x=splits_x,
        splits_y=splits_y,
        all_features=all_features,
        categorical_features=categorical_features,
        lgb_cfg=lgb_cfg,
        monotone_constraints=monotone_vec,
        use_advanced_method=True,
    )

    mono_check = verify_monotonicity(
        mono_model,
        splits_x["train"],
        splits_x["test"],
        numeric_features,
        monotone_map,
        sample_rows=int(lgb_cfg.get("monotone_sample_rows", 100)),
        grid_points=int(lgb_cfg.get("monotone_grid_points", 25)),
    )
    mono_report["monotonicity_check"] = mono_check

    gain_imp = mono_model.booster_.feature_importance(importance_type="gain")
    split_imp = mono_model.booster_.feature_importance(importance_type="split")
    imp_df = (
        pd.DataFrame(
            {
                "feature": list(mono_model.feature_name_),
                "monotone_constraint": monotone_vec,
                "gain_importance": np.round(gain_imp, 4),
                "split_count": split_imp.astype(int),
            }
        )
        .sort_values("gain_importance", ascending=False)
        .reset_index(drop=True)
    )

    comparison_rows: list[dict[str, Any]] = []
    scorecard_auc: float | None = None
    sc_report_path = Path(sc_cfg["output_dir"]) / "validation_report.json"
    if sc_report_path.exists():
        with sc_report_path.open("r", encoding="utf-8") as f:
            sc_report = json.load(f)
        scorecard_auc = float(sc_report["metrics"]["test"]["discrimination"]["roc_auc"])
        comparison_rows.append(extract_comparison_row("optbinning_woe_scorecard", sc_report))
    comparison_rows.append(extract_comparison_row("lightgbm_unconstrained_ref", unconst_report))
    comparison_rows.append(extract_comparison_row("lightgbm_monotonic_champion", mono_report))
    comparison_df = pd.DataFrame(comparison_rows)

    mono_auc = float(mono_report["metrics"]["test"]["discrimination"]["roc_auc"])
    unconst_auc = float(unconst_report["metrics"]["test"]["discrimination"]["roc_auc"])
    mono_auc_cost = round(mono_auc - unconst_auc, 6)
    lift_vs_scorecard = round(mono_auc - scorecard_auc, 6) if scorecard_auc is not None else None

    pred_frames = []
    for name in ("train", "val", "cal", "test"):
        pred_frames.append(
            pl.DataFrame(
                {
                    id_col: splits_ids[name],
                    split_col: [name] * len(splits_ids[name]),
                    target_col: splits_y[name],
                    "lgbm_mono_pd": mono_probs[name],
                    "lgbm_unconst_pd": unconst_probs[name],
                }
            )
        )
    preds_df = pl.concat(pred_frames)

    model_txt_path = out_dir / "champion_model.txt"
    metadata_path = out_dir / "model_metadata.json"
    imp_path = out_dir / "feature_importance_gain.csv"
    comp_csv_path = out_dir / "stage1_model_comparison.csv"
    plot_path = out_dir / "lgbm_diagnostics.png"
    mono_report_path = out_dir / "validation_report.json"
    unconst_report_path = out_dir / "unconstrained_validation_report.json"
    preds_path = out_dir / "stage1_lgbm_predictions.parquet"

    mono_model.booster_.save_model(str(model_txt_path))
    imp_df.to_csv(imp_path, index=False)
    comparison_df.to_csv(comp_csv_path, index=False)
    preds_df.write_parquet(preds_path)
    save_diagnostic_plots(
        splits_y["test"],
        mono_probs["test"],
        unconst_probs["test"],
        imp_df,
        scorecard_auc,
        plot_path,
    )

    metadata: dict[str, Any] = {
        "model_name": mono_report["model_name"],
        "model_file": str(model_txt_path),
        "feature_names": all_features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "categorical_levels": cat_levels,
        "monotone_constraints": dict(zip(all_features, monotone_vec)),
        "best_iteration": mono_report["best_iteration"],
        "auc_diff_vs_unconstrained": mono_auc_cost,
        "auc_lift_vs_scorecard": lift_vs_scorecard,
    }

    mlflow.set_tracking_uri(track_cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(track_cfg["experiment_name"])

    def log_variant(
        report_obj: dict[str, Any],
        extra_params: dict[str, Any],
        artifacts: list[Path],
    ) -> str:
        with mlflow.start_run(run_name=report_obj["run_name"]) as run:
            base_params = {
                "model_family": "lightgbm_binary",
                "monotone_enabled": report_obj["monotone_enabled"],
                "best_iteration": report_obj["best_iteration"],
                "learning_rate": lgb_cfg["learning_rate"],
                "num_leaves": lgb_cfg["num_leaves"],
                "max_depth": lgb_cfg["max_depth"],
                "min_child_samples": lgb_cfg["min_child_samples"],
                "reg_alpha": lgb_cfg["reg_alpha"],
                "reg_lambda": lgb_cfg["reg_lambda"],
                "feature_count": len(all_features),
            }
            base_params.update(extra_params)
            mlflow.log_params(base_params)
            for split_name, m in report_obj["metrics"].items():
                mlflow.log_metrics(
                    {
                        f"{split_name}_auc": m["discrimination"]["roc_auc"],
                        f"{split_name}_gini": m["discrimination"]["gini"],
                        f"{split_name}_ks": m["discrimination"]["ks"],
                        f"{split_name}_brier": m["calibration"]["brier_score"],
                        f"{split_name}_ece": m["calibration"]["ece_10bin"],
                        f"{split_name}_oe_ratio": m["calibration"]["oe_ratio"],
                        f"{split_name}_decile_reversals": m["rank_ordering"]["decile_reversals"],
                    }
                )
                psi_val = m["stability"]["psi_vs_train"]
                if psi_val is not None:
                    mlflow.log_metric(f"{split_name}_psi", psi_val)
            if "monotonicity_check" in report_obj:
                mlflow.log_metric(
                    "monotonicity_violations", report_obj["monotonicity_check"]["total_violations"]
                )
            for art in artifacts:
                mlflow.log_artifact(str(art))
            return str(run.info.run_id)

    with unconst_report_path.open("w", encoding="utf-8") as f:
        json.dump(unconst_report, f, indent=2)
    with mono_report_path.open("w", encoding="utf-8") as f:
        json.dump(mono_report, f, indent=2)
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    unconst_run_id = log_variant(
        unconst_report,
        {"monotone_constraints_method": "none"},
        [unconst_report_path],
    )
    mono_run_id = log_variant(
        mono_report,
        {
            "monotone_constraints_method": lgb_cfg.get("monotone_constraints_method", "intermediate"),
            "constrained_feature_count": int(sum(1 for v in monotone_vec if v != 0)),
        },
        [model_txt_path, metadata_path, imp_path, comp_csv_path, plot_path, mono_report_path],
    )

    unconst_report["mlflow_run_id"] = unconst_run_id
    mono_report["mlflow_run_id"] = mono_run_id
    metadata["mlflow_run_id"] = mono_run_id

    with unconst_report_path.open("w", encoding="utf-8") as f:
        json.dump(unconst_report, f, indent=2)
    with mono_report_path.open("w", encoding="utf-8") as f:
        json.dump(mono_report, f, indent=2)
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "mlflow_run_id_monotonic": mono_run_id,
        "mlflow_run_id_unconstrained": unconst_run_id,
        "best_iteration_monotonic": mono_report["best_iteration"],
        "best_iteration_unconstrained": unconst_report["best_iteration"],
        "monotonicity_check_status": mono_check["status"],
        "monotonicity_total_violations": mono_check["total_violations"],
        "auc_diff_mono_minus_unconstrained": mono_auc_cost,
        "auc_lift_mono_minus_scorecard": lift_vs_scorecard,
        "top_5_features_by_gain": imp_df.head(5).to_dict(orient="records"),
        "test_comparison": comparison_rows,
    }


if __name__ == "__main__":
    summary = run_stage1_gbdt()
    print(json.dumps(summary, indent=2))