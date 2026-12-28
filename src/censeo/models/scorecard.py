from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import polars as pl
import yaml
from optbinning import BinningProcess, Scorecard
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

from censeo.monitoring.validation_suite import evaluate_predictions


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def polars_to_clean_pandas(df: pl.DataFrame, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(df.select(columns).to_dict(as_series=False))


def extract_positive_proba(scorecard: Scorecard, X: pd.DataFrame) -> np.ndarray:
    probs = scorecard.predict_proba(X)
    if probs.ndim != 2 or probs.shape[1] != 2:
        raise ValueError(f"Expected binary probabilities shape (n, 2), got {probs.shape}.")
    est = getattr(scorecard, "estimator_", None)
    if est is not None and hasattr(est, "classes_"):
        matches = np.flatnonzero(est.classes_ == 1)
        if matches.size != 1:
            raise ValueError(f"Could not uniquely locate class 1 in {est.classes_}.")
        pos_idx = int(matches[0])
    else:
        pos_idx = 1
    return np.asarray(probs[:, pos_idx], dtype=np.float64)


def save_diagnostic_plots(
    y_test: np.ndarray,
    p_test: np.ndarray,
    s_test: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    fpr, tpr, _ = roc_curve(y_test, p_test)
    axes[0].plot(fpr, tpr, linewidth=2, label="WoE Scorecard")
    axes[0].plot([0, 1], [0, 1], "--", linewidth=1, label="Random")
    axes[0].set_title("Test ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    order = np.argsort(p_test, kind="mergesort")
    chunks_y = np.array_split(y_test[order], 10)
    chunks_p = np.array_split(p_test[order], 10)
    mean_pred = [float(cp.mean()) for cp in chunks_p if cp.size > 0]
    obs_rate = [float(cy.mean()) for cy in chunks_y if cy.size > 0]
    axes[1].plot(mean_pred, obs_rate, "o-", linewidth=2, label="Deciles")
    max_lim = max(max(mean_pred), max(obs_rate), 0.1) * 1.05
    axes[1].plot([0, max_lim], [0, max_lim], "--", linewidth=1, label="Perfect")
    axes[1].set_title("Test Calibration (10 Bins)")
    axes[1].set_xlabel("Mean Predicted PD")
    axes[1].set_ylabel("Observed Default Rate")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    axes[2].hist(s_test[y_test == 0], bins=30, alpha=0.6, density=True, label="Non-Default (0)")
    axes[2].hist(s_test[y_test == 1], bins=30, alpha=0.6, density=True, label="Default (1)")
    axes[2].set_title("Test Scorecard Distribution")
    axes[2].set_xlabel("Credit Score Points")
    axes[2].set_ylabel("Density")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_stage1_scorecard(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    feat_cfg = cfg["features"]
    track_cfg = cfg["tracking"]
    sc_cfg = cfg["scorecard"]

    features_path = Path(feat_cfg["output_parquet"])
    contract_path = Path(feat_cfg["contract_json"])
    out_dir = Path(sc_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not features_path.exists() or not contract_path.exists():
        raise FileNotFoundError("Run Stage 1 feature pipeline before scorecard training.")

    with contract_path.open("r", encoding="utf-8") as f:
        contract = json.load(f)

    target_col: str = contract["target_col"]
    split_col: str = contract["split_col"]
    numeric_features: list[str] = contract["numeric_features"]
    categorical_features: list[str] = contract["categorical_features"]
    all_features = numeric_features + categorical_features

    df = pl.read_parquet(features_path)
    splits_x: dict[str, pd.DataFrame] = {}
    splits_y: dict[str, np.ndarray] = {}

    for name in ("train", "val", "cal", "test"):
        sub = df.filter(pl.col(split_col) == name)
        if sub.height == 0:
            raise ValueError(f"Split '{name}' is empty.")
        splits_x[name] = polars_to_clean_pandas(sub, all_features)
        splits_y[name] = sub[target_col].to_numpy().astype(np.int64)

    selection_criteria = {"iv": {"min": float(sc_cfg["min_iv"])}}
    binning_process = BinningProcess(
        variable_names=all_features,
        categorical_variables=categorical_features,
        selection_criteria=selection_criteria,
        min_bin_size=float(sc_cfg["min_bin_size"]),
        max_n_bins=int(sc_cfg["max_n_bins"]),
    )

    estimator = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        random_state=int(sc_cfg["random_state"]),
    )

    scorecard = Scorecard(
        binning_process=binning_process,
        estimator=estimator,
        scaling_method="pdo_odds",
        scaling_method_params={
            "pdo": float(sc_cfg["pdo"]),
            "odds": float(sc_cfg["odds"]),
            "scorecard_points": float(sc_cfg["scorecard_points"]),
        },
        intercept_based=True,
        reverse_scorecard=False,
        rounding=True,
    )

    scorecard.fit(
        splits_x["train"],
        splits_y["train"],
        metric_missing="empirical",
        metric_special="empirical",
    )

    selected_features = list(scorecard.binning_process_.get_support(names=True))
    if not selected_features:
        raise ValueError("No features passed the IV selection threshold.")

    iv_summary = scorecard.binning_process_.summary()
    sc_summary = scorecard.table(style="summary")
    sc_detailed = scorecard.table(style="detailed")

    probs: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    for name in ("train", "val", "cal", "test"):
        probs[name] = extract_positive_proba(scorecard, splits_x[name])
        scores[name] = np.asarray(scorecard.score(splits_x[name]), dtype=np.float64)

    score_pd_corr = float(np.corrcoef(scores["test"], probs["test"])[0, 1])

    train_metrics = evaluate_predictions(splits_y["train"], probs["train"])
    train_gini = float(train_metrics["discrimination"]["gini"])

    val_metrics = evaluate_predictions(
        splits_y["val"],
        probs["val"],
        expected_probs=probs["train"],
        reference_gini=train_gini,
    )
    cal_metrics = evaluate_predictions(
        splits_y["cal"],
        probs["cal"],
        expected_probs=probs["train"],
        reference_gini=train_gini,
    )
    test_metrics = evaluate_predictions(
        splits_y["test"],
        probs["test"],
        expected_probs=probs["train"],
        reference_gini=train_gini,
    )

    iv_path = out_dir / "iv_summary.csv"
    sc_sum_path = out_dir / "scorecard_summary.csv"
    sc_det_path = out_dir / "scorecard_detailed.csv"
    plot_path = out_dir / "scorecard_diagnostics.png"
    model_path = out_dir / "scorecard_model.pkl"
    report_path = out_dir / "validation_report.json"

    iv_summary.to_csv(iv_path, index=False)
    sc_summary.to_csv(sc_sum_path, index=False)
    sc_detailed.to_csv(sc_det_path, index=False)
    save_diagnostic_plots(splits_y["test"], probs["test"], scores["test"], plot_path)
    scorecard.save(str(model_path))

    report: dict[str, Any] = {
        "model_name": "optbinning_woe_scorecard_stage1",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "selected_feature_count": len(selected_features),
        "selected_features": selected_features,
        "dropped_features": sorted(set(all_features) - set(selected_features)),
        "score_stats_test": {
            "min": round(float(scores["test"].min()), 2),
            "median": round(float(np.median(scores["test"])), 2),
            "max": round(float(scores["test"].max()), 2),
            "corr_score_vs_pd": round(score_pd_corr, 6),
        },
        "metrics": {
            "train": train_metrics,
            "val": val_metrics,
            "cal": cal_metrics,
            "test": test_metrics,
        },
    }

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(track_cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(track_cfg["experiment_name"])

    with mlflow.start_run(run_name="stage1_optbinning_woe_scorecard") as run:
        mlflow.log_params(
            {
                "model_family": "optbinning_woe_logistic_scorecard",
                "min_iv": sc_cfg["min_iv"],
                "min_bin_size": sc_cfg["min_bin_size"],
                "max_n_bins": sc_cfg["max_n_bins"],
                "pdo": sc_cfg["pdo"],
                "odds": sc_cfg["odds"],
                "scorecard_points": sc_cfg["scorecard_points"],
                "selected_feature_count": len(selected_features),
            }
        )
        for split_name, m in report["metrics"].items():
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

        for artifact in (iv_path, sc_sum_path, sc_det_path, plot_path, report_path, model_path):
            mlflow.log_artifact(str(artifact))

        report["mlflow_run_id"] = run.info.run_id

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    result = run_stage1_scorecard()
    compact = {
        "mlflow_run_id": result["mlflow_run_id"],
        "selected_feature_count": result["selected_feature_count"],
        "selected_features": result["selected_features"],
        "dropped_features": result["dropped_features"],
        "score_stats_test": result["score_stats_test"],
        "test_summary": {
            "auc": result["metrics"]["test"]["discrimination"]["roc_auc"],
            "gini": result["metrics"]["test"]["discrimination"]["gini"],
            "ks": result["metrics"]["test"]["discrimination"]["ks"],
            "gini_drop_vs_train": result["metrics"]["test"]["discrimination"]["gini_drop_vs_train"],
            "disc_status": result["metrics"]["test"]["discrimination"]["status"],
            "brier": result["metrics"]["test"]["calibration"]["brier_score"],
            "oe_ratio": result["metrics"]["test"]["calibration"]["oe_ratio"],
            "ece_10bin": result["metrics"]["test"]["calibration"]["ece_10bin"],
            "cal_status": result["metrics"]["test"]["calibration"]["status"],
            "decile_reversals": result["metrics"]["test"]["rank_ordering"]["decile_reversals"],
            "rank_status": result["metrics"]["test"]["rank_ordering"]["status"],
            "psi_vs_train": result["metrics"]["test"]["stability"]["psi_vs_train"],
            "stab_status": result["metrics"]["test"]["stability"]["status"],
        },
    }
    print(json.dumps(compact, indent=2))