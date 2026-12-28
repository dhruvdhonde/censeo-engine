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
from scipy.special import expit

from censeo.models.gbdt_champion import build_feature_matrix


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_feature_groups(
    feature_groups: dict[str, dict[str, Any]],
    all_features: list[str],
) -> None:
    seen: list[str] = []
    for gcode, meta in feature_groups.items():
        feats = list(meta["features"])
        if not feats:
            raise ValueError(f"Feature group '{gcode}' is empty.")
        seen.extend(feats)
    if len(seen) != len(set(seen)):
        dupes = sorted({f for f in seen if seen.count(f) > 1})
        raise ValueError(f"Features assigned to multiple groups: {dupes}")
    missing = sorted(set(all_features) - set(seen))
    extra = sorted(set(seen) - set(all_features))
    if missing or extra:
        raise ValueError(f"Feature group mismatch. missing={missing}, extra={extra}")


def build_group_shap_matrix(
    feat_contrib: np.ndarray,
    all_features: list[str],
    feature_groups: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, list[str]]:
    feat_idx = {name: i for i, name in enumerate(all_features)}
    group_codes = list(feature_groups.keys())
    gmat = np.zeros((feat_contrib.shape[0], len(group_codes)), dtype=np.float64)
    for gi, gcode in enumerate(group_codes):
        idxs = [feat_idx[f] for f in feature_groups[gcode]["features"]]
        gmat[:, gi] = feat_contrib[:, idxs].sum(axis=1)
    return gmat, group_codes


def run_perturbation_fidelity_check(
    booster: lgb.Booster,
    X_test: pd.DataFrame,
    X_train: pd.DataFrame,
    train_pd: np.ndarray,
    test_raw_pd: np.ndarray,
    decline_positions: np.ndarray,
    primary_codes: list[str | None],
    primary_sources: list[str | None],
    feature_groups: dict[str, dict[str, Any]],
    numeric_features: list[str],
    categorical_features: list[str],
    sample_size: int,
) -> dict[str, Any]:
    ref_cutoff = float(np.quantile(train_pd, 0.25))
    ref_mask = train_pd <= ref_cutoff
    ref_df = X_train.iloc[np.flatnonzero(ref_mask)]

    ref_values: dict[str, Any] = {}
    for col in numeric_features:
        ref_values[col] = float(ref_df[col].dropna().median())
    for col in categorical_features:
        mode_s = ref_df[col].dropna().mode()
        ref_values[col] = str(mode_s.iloc[0]) if len(mode_s) > 0 else "MISSING"

    candidates = [
        int(i)
        for i in decline_positions
        if primary_sources[int(i)] == "MODEL_SHAP" and primary_codes[int(i)] in feature_groups
    ][:sample_size]

    if not candidates:
        return {"status": "SKIPPED", "tested_rows": 0}

    dropped = 0
    deltas: list[float] = []
    for idx in candidates:
        gcode = str(primary_codes[idx])
        old_pd = float(test_raw_pd[idx])
        row_df = X_test.iloc[[idx]].copy()
        for feat in feature_groups[gcode]["features"]:
            if feat in categorical_features:
                row_df[feat] = pd.Categorical(
                    [ref_values[feat]], categories=X_train[feat].cat.categories
                )
            else:
                row_df[feat] = ref_values[feat]
        new_pd = float(expit(booster.predict(row_df, raw_score=True))[0])
        delta = old_pd - new_pd
        deltas.append(delta)
        if delta > 0.0:
            dropped += 1

    rate = dropped / len(candidates)
    return {
        "status": "PASS" if rate >= 0.80 else "INVESTIGATE",
        "reference_population": "train_lowest_pd_quartile_median_or_mode",
        "reference_pd_cutoff": round(ref_cutoff, 6),
        "tested_rows": len(candidates),
        "pd_dropped_count": dropped,
        "fidelity_drop_rate": round(rate, 6),
        "mean_pd_drop": round(float(np.mean(deltas)), 6),
    }


def save_diagnostics_plot(
    global_imp_df: pd.DataFrame,
    freq_decline_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    top_g = global_imp_df.sort_values("mean_abs_shap_log_odds", ascending=True)
    axes[0].barh(top_g["group_code"], top_g["mean_abs_shap_log_odds"], color="#1f4e78")
    axes[0].set_title("Global Mean |Grouped TreeSHAP| (Test Log-Odds)")
    axes[0].set_xlabel("Mean Absolute Log-Odds Contribution")
    axes[0].grid(axis="x", alpha=0.25)

    top_f = freq_decline_df.head(10).iloc[::-1]
    colors = ["#c0392b" if s == "POLICY" else "#2e8b57" for s in top_f["source"]]
    axes[1].barh(top_f["reason_code"], top_f["decline_hit_share"] * 100.0, color=colors)
    axes[1].set_title("Top Reason Codes on Test Auto-Declines (%)")
    axes[1].set_xlabel("Share of Auto-Declines Citing Reason (%)  [Red=Policy, Green=SHAP]")
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_stage1_adverse_action(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    feat_cfg = cfg["features"]
    lgb_cfg = cfg["lgbm"]
    cal_cfg = cfg["calibration"]
    pol_cfg = cfg["policy"]
    aa_cfg = cfg["adverse_action"]
    track_cfg = cfg["tracking"]

    max_reasons = int(aa_cfg["max_reasons"])
    feature_groups: dict[str, dict[str, Any]] = aa_cfg["feature_groups"]
    rules_meta: dict[str, dict[str, Any]] = pol_cfg["rules_meta"]

    out_dir = Path(aa_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = Path(lgb_cfg["output_dir"]) / "model_metadata.json"
    feat_path = Path(feat_cfg["output_parquet"])
    cal_path = Path(cal_cfg["output_dir"]) / "stage1_calibrated_predictions.parquet"
    pol_path = Path(pol_cfg["output_dir"]) / "stage1_policy_decisions.parquet"

    for req in (meta_path, feat_path, cal_path, pol_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing required input: {req}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    numeric_features: list[str] = list(meta["numeric_features"])
    categorical_features: list[str] = list(meta["categorical_features"])
    all_features: list[str] = list(meta["feature_names"])
    cat_levels: dict[str, list[str]] = meta["categorical_levels"]

    validate_feature_groups(feature_groups, all_features)

    booster = lgb.Booster(model_file=meta["model_file"])
    if list(booster.feature_name()) != all_features:
        raise ValueError("Booster feature order does not match model_metadata.json.")

    feat_df = pl.read_parquet(feat_path).select(["row_id", *all_features])
    cal_df = pl.read_parquet(cal_path).select(["row_id", "raw_pd"])
    pol_df = pl.read_parquet(pol_path).select(
        [
            "row_id",
            "split",
            "loan_status",
            "calibrated_pd",
            "model_action",
            "policy_status",
            "triggered_hard_codes",
            "triggered_refer_codes",
            "primary_policy_code",
            "final_decision",
            "decision_source",
        ]
    )

    joined = pol_df.join(cal_df, on="row_id", how="inner").join(feat_df, on="row_id", how="inner").sort("row_id")
    if joined.height != pol_df.height or joined.height != feat_df.height or joined.height != cal_df.height:
        raise ValueError("Row count mismatch while joining features, predictions, and policy outputs.")

    X_all = build_feature_matrix(joined, numeric_features, categorical_features, cat_levels)
    raw_margin = np.asarray(booster.predict(X_all, raw_score=True), dtype=np.float64)
    contrib = np.asarray(booster.predict(X_all, pred_contrib=True), dtype=np.float64)
    if contrib.shape != (joined.height, len(all_features) + 1):
        raise ValueError(f"Unexpected pred_contrib shape: {contrib.shape}")

    feat_contrib = contrib[:, :-1]
    bias_vals = contrib[:, -1]
    saved_raw_pd = np.asarray(joined["raw_pd"].to_numpy(), dtype=np.float64)

    max_add_err = float(np.max(np.abs(feat_contrib.sum(axis=1) + bias_vals - raw_margin)))
    max_prob_err = float(np.max(np.abs(expit(raw_margin) - saved_raw_pd)))
    if max_add_err >= 1e-5:
        raise RuntimeError(f"TreeSHAP additivity check failed: max_err={max_add_err}")
    if max_prob_err >= 1e-4:
        raise RuntimeError(f"Booster vs saved raw_pd parity check failed: max_err={max_prob_err}")

    group_mat, group_codes = build_group_shap_matrix(feat_contrib, all_features, feature_groups)
    max_grp_err = float(np.max(np.abs(group_mat.sum(axis=1) + bias_vals - raw_margin)))
    if max_grp_err >= 1e-5:
        raise RuntimeError(f"Grouped TreeSHAP additivity check failed: max_err={max_grp_err}")

    splits = joined["split"].to_list()
    row_ids = joined["row_id"].to_list()
    labels = joined["loan_status"].to_list()
    cal_pds = joined["calibrated_pd"].to_numpy().astype(np.float64)
    final_decs = joined["final_decision"].to_list()
    dec_srcs = joined["decision_source"].to_list()
    pol_statuses = joined["policy_status"].to_list()
    hard_strs = joined["triggered_hard_codes"].to_list()
    refer_strs = joined["triggered_refer_codes"].to_list()
    prim_pol_codes = joined["primary_policy_code"].to_list()

    notice_types: list[str] = []
    reason_counts: list[int] = []
    prim_codes: list[str | None] = []
    prim_sources: list[str | None] = []
    prim_texts: list[str | None] = []
    codes_json_list: list[str] = []
    details_json_list: list[str] = []
    has_protected_list: list[int] = []
    pos_share_list: list[float | None] = []
    policy_first_ok = True

    for i in range(joined.height):
        fdec = str(final_decs[i])
        if fdec == "AUTO_APPROVE":
            notice_types.append("APPROVAL")
            reason_counts.append(0)
            prim_codes.append(None)
            prim_sources.append(None)
            prim_texts.append(None)
            codes_json_list.append("[]")
            details_json_list.append("[]")
            has_protected_list.append(0)
            pos_share_list.append(None)
            continue

        notice_types.append("ADVERSE_ACTION" if fdec == "AUTO_DECLINE" else "MANUAL_REVIEW")
        reasons: list[dict[str, Any]] = []

        if pol_statuses[i] == "HARD_DECLINE" and hard_strs[i]:
            for pcode in str(hard_strs[i]).split("|"):
                if len(reasons) >= max_reasons:
                    break
                reasons.append(
                    {
                        "source": "POLICY",
                        "code": pcode,
                        "reason": str(rules_meta[pcode]["reason_text"]),
                        "shap_log_odds": None,
                        "protected_flag": False,
                    }
                )
            if not reasons or reasons[0]["code"] != prim_pol_codes[i]:
                policy_first_ok = False
        elif refer_strs[i]:
            for pcode in str(refer_strs[i]).split("|"):
                if len(reasons) >= max_reasons:
                    break
                reasons.append(
                    {
                        "source": "POLICY",
                        "code": pcode,
                        "reason": str(rules_meta[pcode]["reason_text"]),
                        "shap_log_odds": None,
                        "protected_flag": False,
                    }
                )
            if dec_srcs[i] == "POLICY_OVERRIDE_REFER" and (
                not reasons or reasons[0]["code"] != prim_pol_codes[i]
            ):
                policy_first_ok = False

        pos_items = [
            (float(group_mat[i, gi]), group_codes[gi])
            for gi in range(len(group_codes))
            if group_mat[i, gi] > 0.0
        ]
        pos_items.sort(key=lambda t: t[0], reverse=True)
        total_pos = sum(v for v, _ in pos_items)

        rem = max_reasons - len(reasons)
        explained_pos = 0.0
        used_model_reason = False
        for val, gcode in pos_items[:rem]:
            gmeta = feature_groups[gcode]
            reasons.append(
                {
                    "source": "MODEL_SHAP",
                    "code": gcode,
                    "reason": str(gmeta["reason_text"]),
                    "shap_log_odds": round(val, 6),
                    "protected_flag": bool(gmeta.get("protected_flag", False)),
                }
            )
            explained_pos += val
            used_model_reason = True

        reason_counts.append(len(reasons))
        prim_codes.append(reasons[0]["code"] if reasons else None)
        prim_sources.append(reasons[0]["source"] if reasons else None)
        prim_texts.append(reasons[0]["reason"] if reasons else None)
        codes_json_list.append(json.dumps([r["code"] for r in reasons]))
        details_json_list.append(json.dumps(reasons))
        has_protected_list.append(int(any(r["protected_flag"] for r in reasons)))
        pos_share_list.append(
            round(explained_pos / total_pos, 6) if (used_model_reason and total_pos > 0.0) else None
        )

    if not policy_first_ok:
        raise RuntimeError("Policy priority audit failed: policy code was not ranked first.")

    notices_df = pl.DataFrame(
        {
            "row_id": row_ids,
            "split": splits,
            "loan_status": labels,
            "calibrated_pd": cal_pds,
            "final_decision": final_decs,
            "decision_source": dec_srcs,
            "notice_type": notice_types,
            "reason_count": reason_counts,
            "primary_reason_code": prim_codes,
            "primary_reason_source": prim_sources,
            "primary_reason_text": prim_texts,
            "contains_protected_flag": has_protected_list,
            "pos_shap_explained_share": pl.Series("pos_shap_explained_share", pos_share_list, dtype=pl.Float64),
            "reason_codes_json": codes_json_list,
            "reasons_detail_json": details_json_list,
        }
    )

    test_idx = np.flatnonzero(np.array(splits) == "test")
    train_idx = np.flatnonzero(np.array(splits) == "train")
    test_notices = notices_df[test_idx.tolist()]

    gshap_test_dict: dict[str, Any] = {
        "row_id": [row_ids[int(i)] for i in test_idx],
        "expected_base_log_odds": bias_vals[test_idx],
        "raw_margin": raw_margin[test_idx],
    }
    for gi, gcode in enumerate(group_codes):
        gshap_test_dict[gcode] = group_mat[test_idx, gi]
    gshap_test_df = pl.DataFrame(gshap_test_dict)

    global_imp_rows = [
        {
            "group_code": gcode,
            "protected_flag": bool(feature_groups[gcode].get("protected_flag", False)),
            "mean_abs_shap_log_odds": round(float(np.mean(np.abs(group_mat[test_idx, gi]))), 6),
        }
        for gi, gcode in enumerate(group_codes)
    ]
    global_imp_df = pd.DataFrame(global_imp_rows).sort_values("mean_abs_shap_log_odds", ascending=False)

    decline_test = test_notices.filter(pl.col("final_decision") == "AUTO_DECLINE")
    review_test = test_notices.filter(pl.col("final_decision") == "HUMAN_REVIEW")
    n_dec = max(decline_test.height, 1)
    n_rev = max(review_test.height, 1)

    dec_counts: dict[str, tuple[str, int]] = {}
    for detail_str in decline_test["reasons_detail_json"].to_list():
        for item in json.loads(detail_str):
            c = item["code"]
            s = item["source"]
            prev = dec_counts.get(c, (s, 0))
            dec_counts[c] = (s, prev[1] + 1)

    rev_counts: dict[str, int] = {}
    for detail_str in review_test["reasons_detail_json"].to_list():
        for item in json.loads(detail_str):
            c = item["code"]
            rev_counts[c] = rev_counts.get(c, 0) + 1

    all_seen_codes = sorted(set(dec_counts.keys()) | set(rev_counts.keys()))
    freq_rows: list[dict[str, Any]] = []
    for c in all_seen_codes:
        src = "POLICY" if c in rules_meta else "MODEL_SHAP"
        dc = dec_counts.get(c, (src, 0))[1]
        rc = rev_counts.get(c, 0)
        freq_rows.append(
            {
                "reason_code": c,
                "source": src,
                "decline_hit_count": dc,
                "decline_hit_share": round(dc / n_dec, 6),
                "review_hit_count": rc,
                "review_hit_share": round(rc / n_rev, 6),
            }
        )
    freq_df = pd.DataFrame(freq_rows).sort_values(
        ["decline_hit_share", "review_hit_share"], ascending=False
    )

    test_decline_local_pos = np.flatnonzero(
        (np.array(splits) == "test") & (np.array(final_decs) == "AUTO_DECLINE")
    )
    fidelity = run_perturbation_fidelity_check(
        booster=booster,
        X_test=X_all,
        X_train=X_all.iloc[train_idx.tolist()].reset_index(drop=True),
        train_pd=saved_raw_pd[train_idx],
        test_raw_pd=saved_raw_pd,
        decline_positions=test_decline_local_pos,
        primary_codes=prim_codes,
        primary_sources=prim_sources,
        feature_groups=feature_groups,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        sample_size=int(aa_cfg.get("fidelity_sample_size", 100)),
    )

    model_dec_shares = (
        decline_test.filter(pl.col("decision_source") == "MODEL_CONFORMAL")[
            "pos_shap_explained_share"
        ]
        .drop_nulls()
        .to_numpy()
    )
    mean_top4_pos_share = (
        round(float(np.mean(model_dec_shares)), 6) if model_dec_shares.size > 0 else None
    )

    protected_decline_hits = int(
        decline_test.select(pl.col("contains_protected_flag").sum()).item()
    )
    protected_review_hits = int(
        review_test.select(pl.col("contains_protected_flag").sum()).item()
    )
    zero_reason_non_approve = int(
        test_notices.filter((pl.col("final_decision") != "AUTO_APPROVE") & (pl.col("reason_count") == 0)).height
    )

    samples: dict[str, Any] = {}
    for key, filt in (
        ("policy_knockout_example", pl.col("decision_source") == "POLICY_KNOCKOUT"),
        ("model_auto_decline_example", (pl.col("final_decision") == "AUTO_DECLINE") & (pl.col("decision_source") == "MODEL_CONFORMAL")),
        ("human_review_example", pl.col("final_decision") == "HUMAN_REVIEW"),
    ):
        sub = test_notices.filter(filt)
        if sub.height > 0:
            r = sub.row(0, named=True)
            samples[key] = {
                "row_id": r["row_id"],
                "calibrated_pd": round(float(r["calibrated_pd"]), 6),
                "final_decision": r["final_decision"],
                "decision_source": r["decision_source"],
                "notice_type": r["notice_type"],
                "reasons": json.loads(r["reasons_detail_json"]),
            }

    notices_out = out_dir / "stage1_adverse_action_notices.parquet"
    gshap_out = out_dir / "stage1_grouped_shap_test.parquet"
    freq_out = out_dir / "reason_code_frequency_test.csv"
    samples_out = out_dir / "sample_adverse_action_notices.json"
    plot_out = out_dir / "adverse_action_diagnostics.png"
    report_out = out_dir / "validation_report.json"

    notices_df.write_parquet(notices_out)
    gshap_test_df.write_parquet(gshap_out)
    freq_df.to_csv(freq_out, index=False)
    with samples_out.open("w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    save_diagnostics_plot(global_imp_df, freq_df, plot_out)

    report: dict[str, Any] = {
        "module_name": "stage1_grouped_treeshap_adverse_action",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "background_reference": "lightgbm_tree_path_dependent_train_expected_log_odds",
        "mean_expected_base_log_odds_test": round(float(np.mean(bias_vals[test_idx])), 6),
        "mean_expected_base_pd_test": round(float(expit(np.mean(bias_vals[test_idx]))), 6),
        "checks": {
            "treeshap_additivity_max_err": round(max_add_err, 12),
            "grouped_additivity_max_err": round(max_grp_err, 12),
            "booster_vs_saved_raw_pd_max_err": round(max_prob_err, 12),
            "policy_override_ranked_first": "PASS",
            "zero_reason_non_approve_count_test": zero_reason_non_approve,
        },
        "test_summary": {
            "test_auto_declines": decline_test.height,
            "test_human_reviews": review_test.height,
            "mean_pos_shap_share_top4_model_declines": mean_top4_pos_share,
            "protected_age_flag_hits_in_declines": protected_decline_hits,
            "protected_age_flag_hits_in_reviews": protected_review_hits,
        },
        "perturbation_fidelity_check": fidelity,
        "global_group_importance_test": global_imp_rows,
        "top_5_decline_reasons_test": freq_df.head(5).to_dict(orient="records"),
    }

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(track_cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(track_cfg["experiment_name"])

    with mlflow.start_run(run_name="stage1_grouped_treeshap_adverse_action") as run:
        mlflow.log_params(
            {
                "explainer": "lightgbm_native_pred_contrib_treeshap",
                "feature_group_count": len(group_codes),
                "max_reasons": max_reasons,
                "fidelity_sample_size": int(aa_cfg.get("fidelity_sample_size", 100)),
            }
        )
        mlflow.log_metrics(
            {
                "treeshap_additivity_max_err": max_add_err,
                "booster_prob_parity_max_err": max_prob_err,
                "test_zero_reason_non_approve": zero_reason_non_approve,
                "test_protected_age_decline_hits": protected_decline_hits,
                "test_mean_top4_pos_shap_share": mean_top4_pos_share or 0.0,
                "fidelity_drop_rate": fidelity.get("fidelity_drop_rate", 0.0),
            }
        )
        for art in (freq_out, samples_out, plot_out, report_out):
            mlflow.log_artifact(str(art))
        report["mlflow_run_id"] = str(run.info.run_id)

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    print(json.dumps(run_stage1_adverse_action(), indent=2))