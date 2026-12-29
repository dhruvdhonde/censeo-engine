from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import dice_ml
import joblib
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

from censeo.compliance.policy_gate import evaluate_single_application
from censeo.models.gbdt_champion import build_feature_matrix
from censeo.risk_math.calibration import apply_platt, predict_mondrian_sets

BASE_NUM = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "cb_person_cred_hist_length",
    "prior_default_flag",
    "emp_length_is_missing",
    "any_quality_flag",
]
BASE_CAT = ["person_home_ownership", "loan_intent"]
BASE_ALL = BASE_NUM + BASE_CAT


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def decode_single_action(pis_row: np.ndarray) -> str:
    in_0, in_1 = bool(pis_row[0]), bool(pis_row[1])
    if in_0 and not in_1:
        return "AUTO_APPROVE"
    if not in_0 and in_1:
        return "AUTO_DECLINE"
    return "HUMAN_REVIEW"


class CenseoRecourseWrapper:
    """Fast model wrapper recomputing derived ratios before LightGBM + Platt scoring."""

    def __init__(
        self,
        booster: lgb.Booster,
        platt: Any,
        meta: dict[str, Any],
        parity_sample: pd.DataFrame,
    ) -> None:
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.booster = booster
        self.platt = platt
        self.num_feats: list[str] = list(meta["numeric_features"])
        self.cat_feats: list[str] = list(meta["categorical_features"])
        self.all_feats: list[str] = list(meta["feature_names"])
        self.cat_levels: dict[str, list[str]] = meta["categorical_levels"]
        self.cat_maps: dict[str, dict[str, float]] = {
            c: {lvl: float(i) for i, lvl in enumerate(self.cat_levels[c])}
            for c in self.cat_feats
        }
        self.calls = 0

        pd_fast = self._predict_numpy_path(parity_sample)
        pd_ref = self._predict_df_path(parity_sample)
        max_diff = float(np.max(np.abs(pd_fast - pd_ref)))
        self.use_numpy_path = max_diff < 1e-9
        self.fast_vs_df_parity = round(max_diff, 12)

    def _compute_derived_arrays(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        v = {c: pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float64) for c in BASE_NUM}
        age = v["person_age"]
        inc = v["person_income"]
        emp = v["person_emp_length"]
        amt = v["loan_amnt"]
        ch = v["cb_person_cred_hist_length"]

        safe_inc = np.where(inc > 0.0, inc, 1.0)
        safe_age_gap = np.where(age > 14.0, age - 14.0, 1.0)

        v["loan_to_income_calc"] = np.where(
            np.isfinite(inc) & (inc > 0.0) & np.isfinite(amt), amt / safe_inc, np.nan
        )
        v["emp_to_age_ratio"] = np.where(
            np.isfinite(age) & (age > 14.0) & np.isfinite(emp), emp / safe_age_gap, np.nan
        )
        v["cred_hist_to_age_ratio"] = np.where(
            np.isfinite(age) & (age > 14.0) & np.isfinite(ch), ch / safe_age_gap, np.nan
        )
        v["emp_minus_cred_hist"] = emp - ch
        v["annual_surplus_proxy"] = inc - amt
        return v

    def _predict_numpy_path(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        v = self._compute_derived_arrays(X)
        mat = np.empty((n, len(self.all_feats)), dtype=np.float64)
        for j, col in enumerate(self.all_feats):
            if col in self.cat_maps:
                cmap = self.cat_maps[col]
                vals = X[col].astype(str).tolist()
                mat[:, j] = [cmap.get(val, np.nan) for val in vals]
            else:
                mat[:, j] = v[col]
        raw_pd = expit(self.booster.predict(mat, raw_score=True))
        return apply_platt(self.platt, raw_pd)

    def _predict_df_path(self, X: pd.DataFrame) -> np.ndarray:
        v = self._compute_derived_arrays(X)
        cols: dict[str, Any] = {c: v[c] for c in self.num_feats}
        for c in self.cat_feats:
            cols[c] = pd.Categorical(X[c].astype(str).tolist(), categories=self.cat_levels[c])
        raw_pd = expit(self.booster.predict(pd.DataFrame(cols), raw_score=True))
        return apply_platt(self.platt, raw_pd)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.calls += 1
        cal_pd = self._predict_numpy_path(X) if self.use_numpy_path else self._predict_df_path(X)
        return np.column_stack([1.0 - cal_pd, cal_pd])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


def build_record_for_policy(row: dict[str, Any], loan_amnt: float, income: float) -> dict[str, Any]:
    lti = (loan_amnt / income) if income > 0.0 else None
    return {
        "person_age": row["person_age"],
        "person_income": income,
        "loan_amnt": loan_amnt,
        "loan_to_income_calc": lti,
        "prior_default_flag": row["prior_default_flag"],
        "emp_length_is_missing": row["emp_length_is_missing"],
        "any_quality_flag": row["any_quality_flag"],
    }


def select_eval_cohort(test_df: pl.DataFrame, rec_cfg: dict[str, Any]) -> pl.DataFrame:
    dec_df = test_df.filter(pl.col("final_decision") == "AUTO_DECLINE").sort("row_id")
    n_model = int(rec_cfg["sample_model_conformal_declines"])
    n_refer = int(rec_cfg["sample_refer_flagged_declines"])
    n_ko = int(rec_cfg["sample_policy_knockout_declines"])

    # Prefer complete non-null rows so parity check never relies on silent median fill.
    complete = dec_df.filter(
        pl.col("person_age").is_not_null() & pl.col("person_emp_length").is_not_null()
    )

    s_model = complete.filter(pl.col("decision_source") == "MODEL_CONFORMAL").head(n_model)
    s_refer = complete.filter(pl.col("decision_source") == "MODEL_CONFORMAL_WITH_REFER_FLAG").head(n_refer)
    s_ko = complete.filter(pl.col("decision_source") == "POLICY_KNOCKOUT").head(n_ko)

    parts = [p for p in (s_model, s_refer, s_ko) if p.height > 0]
    if not parts:
        raise ValueError("No eligible AUTO_DECLINE rows found in test split.")
    return pl.concat(parts).sort("row_id")


def format_recourse_message(
    status: str,
    orig_amt: float,
    orig_inc: float,
    cf_amt: float | None,
    cf_inc: float | None,
    new_dec: str | None,
    primary_pol_code: str | None,
) -> str:
    if status in ("VALID_AUTO_APPROVE", "VALID_RISK_CLEARED_STILL_REFER") and cf_amt is not None and cf_inc is not None:
        changes: list[str] = []
        if orig_amt - cf_amt >= 1.0:
            pct = (orig_amt - cf_amt) / max(orig_amt, 1.0) * 100.0
            changes.append(f"reduce requested loan from {orig_amt:,.0f} to {cf_amt:,.0f} (-{pct:.1f}%)")
        if cf_inc - orig_inc >= 1.0:
            pct = (cf_inc - orig_inc) / max(orig_inc, 1.0) * 100.0
            changes.append(f"increase verified annual income from {orig_inc:,.0f} to {cf_inc:,.0f} (+{pct:.1f}%)")
        action_str = " and ".join(changes) if changes else "no material adjustment needed"
        if status == "VALID_AUTO_APPROVE":
            return f"To reach auto-approval risk band, {action_str}."
        return (
            f"To clear the model risk threshold, {action_str}; "
            f"application still routes to {new_dec} due to policy flag ({primary_pol_code})."
        )
    if status == "POLICY_KNOCKOUT_NOT_RESOLVABLE":
        return f"Declined by hard policy rule ({primary_pol_code}); cannot be resolved within editable loan/income bounds."
    if status == "INFEASIBLE_IN_PERMITTED_RANGE":
        return "Even at minimum loan amount and maximum permitted income (+50%), risk stays above auto-approval threshold."
    return "No compliant counterfactual found within the permitted search budget."


def save_recourse_plot(plans_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))

    counts = plans_df["recourse_status"].value_counts()
    labels = counts.index.tolist()[::-1]
    vals = counts.values.tolist()[::-1]
    color_map = {
        "VALID_AUTO_APPROVE": "#2e8b57",
        "VALID_RISK_CLEARED_STILL_REFER": "#d99b00",
        "POLICY_KNOCKOUT_NOT_RESOLVABLE": "#8e44ad",
        "INFEASIBLE_IN_PERMITTED_RANGE": "#c0392b",
        "NO_CF_FOUND_IN_BUDGET": "#7f8c8d",
    }
    colors = [color_map.get(lbl, "#3b6e8c") for lbl in labels]
    axes[0].barh(labels, vals, color=colors)
    for i, v in enumerate(vals):
        axes[0].text(v + 0.2, i, str(v), va="center", fontsize=8.5)
    axes[0].set_title("Recourse Outcomes (Evaluated Test Declines)")
    axes[0].set_xlabel("Application Count")
    axes[0].grid(axis="x", alpha=0.25)

    valid = plans_df[
        plans_df["recourse_status"].isin(["VALID_AUTO_APPROVE", "VALID_RISK_CLEARED_STILL_REFER"])
    ]
    if not valid.empty:
        for st, grp in valid.groupby("recourse_status"):
            axes[1].scatter(
                grp["loan_reduction_pct"],
                grp["income_increase_pct"],
                s=65,
                alpha=0.85,
                color=color_map.get(st, "#2e8b57"),
                label=st,
            )
        axes[1].set_xlabel("Loan Amount Reduction (%)")
        axes[1].set_ylabel("Required Income Increase (%)")
        axes[1].set_title("Required Adjustments for Valid Risk-Cleared Plans")
        axes[1].legend(fontsize=7.5)
        axes[1].grid(alpha=0.25)
    else:
        axes[1].text(0.5, 0.5, "No valid counterfactuals found", ha="center", va="center")
        axes[1].set_axis_off()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_stage1_recourse(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    t_start = time.time()
    cfg = load_yaml(config_path)
    lgb_cfg = cfg["lgbm"]
    cal_cfg = cfg["calibration"]
    pol_cfg = cfg["policy"]
    feat_cfg = cfg["features"]
    rec_cfg = cfg["recourse"]
    track_cfg = cfg["tracking"]

    out_dir = Path(rec_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads(Path(lgb_cfg["output_dir"], "model_metadata.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=meta["model_file"])
    bundle = joblib.load(Path(cal_cfg["output_dir"], "calibration_bundle.joblib"))
    platt = bundle["platt_calibrator"]
    prim_profile = str(bundle["primary_mondrian_profile"])
    mondrian_thr = bundle["mondrian_thresholds"][prim_profile]
    t_low = float(mondrian_thr["t_low"])
    stopping_thr_class0 = float(1.0 - t_low)

    feat_df = pl.read_parquet(feat_cfg["output_parquet"]).select(["row_id", *BASE_ALL])
    pol_df = pl.read_parquet(Path(pol_cfg["output_dir"], "stage1_policy_decisions.parquet")).select(
        [
            "row_id",
            "split",
            "loan_status",
            "calibrated_pd",
            "model_action",
            "policy_status",
            "primary_policy_code",
            "final_decision",
            "decision_source",
        ]
    )
    joined = pol_df.join(feat_df, on="row_id", how="inner").sort("row_id")
    if joined.height != pol_df.height:
        raise ValueError("Row count mismatch joining policy decisions and features.")

    tr_complete = joined.filter(
        (pl.col("split") == "train")
        & pl.col("person_age").is_not_null()
        & pl.col("person_emp_length").is_not_null()
    ).select([*BASE_ALL, "loan_status"])
    tr_pd = tr_complete.to_pandas()
    for c in BASE_NUM:
        tr_pd[c] = tr_pd[c].astype(float)
    for c in BASE_CAT:
        tr_pd[c] = tr_pd[c].astype(str)

    cohort = select_eval_cohort(joined.filter(pl.col("split") == "test"), rec_cfg)
    cohort_pd = cohort.select(BASE_ALL).to_pandas()
    for c in BASE_NUM:
        cohort_pd[c] = cohort_pd[c].astype(float)
    for c in BASE_CAT:
        cohort_pd[c] = cohort_pd[c].astype(str)

    wrapper = CenseoRecourseWrapper(booster, platt, meta, cohort_pd)
    orig_pds_check = wrapper.predict_proba(cohort_pd)[:, 1]
    saved_pds = cohort["calibrated_pd"].to_numpy().astype(np.float64)
    wrapper_parity_err = float(np.max(np.abs(orig_pds_check - saved_pds)))
    if wrapper_parity_err >= 1e-6:
        raise RuntimeError(f"Wrapper parity check failed: max_err={wrapper_parity_err}")

    print(
        f"Loaded bundle | path={'numpy' if wrapper.use_numpy_path else 'df'} "
        f"| parity={wrapper_parity_err:.2e} | t_low={t_low:.6f} | cohort={cohort.height}",
        flush=True,
    )

    bg_sample = tr_pd.sample(
        min(int(rec_cfg["background_rows"]), len(tr_pd)),
        random_state=int(rec_cfg["random_seed"]),
    )
    data_if = dice_ml.Data(
        dataframe=bg_sample,
        continuous_features=BASE_NUM,
        outcome_name="loan_status",
    )
    model_if = dice_ml.Model(model=wrapper, backend="sklearn")
    explainer = dice_ml.Dice(data_if, model_if, method="random")

    features_to_vary = list(rec_cfg["features_to_vary"])
    immutable_features = list(rec_cfg["immutable_features"])
    min_loan = float(rec_cfg["min_loan_amount"])
    min_loan_ratio = float(rec_cfg["min_loan_ratio"])
    max_inc_mult = float(rec_cfg["max_income_multiplier"])
    total_cfs = int(rec_cfg["total_cfs"])
    sample_size = int(rec_cfg["dice_sample_size"])
    seed = int(rec_cfg["random_seed"])

    plan_rows: list[dict[str, Any]] = []
    immut_violations = 0
    direction_violations = 0

    for i in range(cohort.height):
        t_row = time.time()
        row_meta = cohort.row(i, named=True)
        q_row = cohort_pd.iloc[[i]].copy()
        orig_amt = float(q_row["loan_amnt"].iloc[0])
        orig_inc = float(q_row["person_income"].iloc[0])
        orig_pd = float(orig_pds_check[i])
        lo_amt = max(min_loan, round(orig_amt * min_loan_ratio, 2))
        hi_amt = orig_amt
        lo_inc = orig_inc
        hi_inc = round(orig_inc * max_inc_mult, 2)

        # Skip hard non-editable rules immediately (e.g., age below 21 or income below floor even at +50%).
        pol_code = row_meta["primary_policy_code"]
        if pol_code == "POL_MIN_AGE" or (pol_code == "POL_MIN_INCOME" and hi_inc < float(pol_cfg["min_income_floor"])):
            status = "POLICY_KNOCKOUT_NOT_RESOLVABLE"
            best_plan = None
        else:
            # Corner check: if even min-loan + max-income cannot reach t_low, DiCE cannot succeed.
            corner = q_row.copy()
            corner["loan_amnt"] = lo_amt
            corner["person_income"] = hi_inc
            corner_pd = float(wrapper.predict_proba(corner)[0, 1])
            corner_pol = evaluate_single_application(
                build_record_for_policy(row_meta, lo_amt, hi_inc),
                decode_single_action(predict_mondrian_sets(np.array([corner_pd]), mondrian_thr)[0]),
                pol_cfg,
            )
            if corner_pd > t_low:
                status = "INFEASIBLE_IN_PERMITTED_RANGE"
                best_plan = None
            elif corner_pol["policy_status"] == "HARD_DECLINE":
                status = "POLICY_KNOCKOUT_NOT_RESOLVABLE"
                best_plan = None
            else:
                valid_candidates: list[dict[str, Any]] = []
                try:
                    cf_obj = explainer.generate_counterfactuals(
                        q_row,
                        total_CFs=total_cfs,
                        desired_class=0,
                        features_to_vary=features_to_vary,
                        permitted_range={
                            "loan_amnt": [lo_amt, hi_amt],
                            "person_income": [lo_inc, hi_inc],
                        },
                        stopping_threshold=stopping_thr_class0,
                        posthoc_sparsity_param=0.0,
                        sample_size=sample_size,
                        random_seed=seed + i,
                        verbose=False,
                    )
                    cf_df = cf_obj.cf_examples_list[0].final_cfs_df
                except Exception:
                    cf_df = None

                if cf_df is not None and not cf_df.empty:
                    cf_pds = wrapper.predict_proba(cf_df[BASE_ALL])[:, 1]
                    for j in range(len(cf_df)):
                        cand = cf_df.iloc[j]
                        for col in immutable_features:
                            if str(cand[col]) != str(q_row[col].iloc[0]):
                                immut_violations += 1
                                continue
                        cf_amt = float(cand["loan_amnt"])
                        cf_inc = float(cand["person_income"])
                        if cf_amt > orig_amt + 1e-6 or cf_inc < orig_inc - 1e-6:
                            direction_violations += 1
                            continue
                        cf_pd = float(cf_pds[j])
                        if cf_pd > t_low + 1e-9:
                            continue
                        cf_model_act = decode_single_action(
                            predict_mondrian_sets(np.array([cf_pd]), mondrian_thr)[0]
                        )
                        cf_pol = evaluate_single_application(
                            build_record_for_policy(row_meta, cf_amt, cf_inc),
                            cf_model_act,
                            pol_cfg,
                        )
                        if cf_pol["policy_status"] == "HARD_DECLINE":
                            continue
                        loan_red_pct = (orig_amt - cf_amt) / max(orig_amt, 1.0) * 100.0
                        inc_inc_pct = (cf_inc - orig_inc) / max(orig_inc, 1.0) * 100.0
                        effort = (loan_red_pct + inc_inc_pct) / 100.0
                        valid_candidates.append(
                            {
                                "cf_amt": round(cf_amt, 2),
                                "cf_inc": round(cf_inc, 2),
                                "cf_pd": round(cf_pd, 6),
                                "cf_model_action": cf_model_act,
                                "cf_policy_status": cf_pol["policy_status"],
                                "cf_final_decision": cf_pol["final_decision"],
                                "cf_primary_policy_code": cf_pol["primary_policy_code"],
                                "loan_reduction_pct": round(loan_red_pct, 2),
                                "income_increase_pct": round(inc_inc_pct, 2),
                                "effort_score": round(effort, 6),
                            }
                        )

                if valid_candidates:
                    valid_candidates.sort(key=lambda d: d["effort_score"])
                    best_plan = valid_candidates[0]
                    status = (
                        "VALID_AUTO_APPROVE"
                        if best_plan["cf_final_decision"] == "AUTO_APPROVE"
                        else "VALID_RISK_CLEARED_STILL_REFER"
                    )
                else:
                    status = "NO_CF_FOUND_IN_BUDGET"
                    best_plan = None

        msg = format_recourse_message(
            status=status,
            orig_amt=orig_amt,
            orig_inc=orig_inc,
            cf_amt=best_plan["cf_amt"] if best_plan else None,
            cf_inc=best_plan["cf_inc"] if best_plan else None,
            new_dec=best_plan["cf_final_decision"] if best_plan else None,
            primary_pol_code=(best_plan["cf_primary_policy_code"] if best_plan else pol_code),
        )

        row_out = {
            "row_id": int(row_meta["row_id"]),
            "orig_decision_source": str(row_meta["decision_source"]),
            "orig_primary_policy_code": pol_code,
            "orig_pd": round(orig_pd, 6),
            "orig_loan_amnt": round(orig_amt, 2),
            "orig_income": round(orig_inc, 2),
            "recourse_status": status,
            "cf_loan_amnt": best_plan["cf_amt"] if best_plan else None,
            "cf_income": best_plan["cf_inc"] if best_plan else None,
            "loan_reduction_pct": best_plan["loan_reduction_pct"] if best_plan else None,
            "income_increase_pct": best_plan["income_increase_pct"] if best_plan else None,
            "cf_pd": best_plan["cf_pd"] if best_plan else None,
            "cf_policy_status": best_plan["cf_policy_status"] if best_plan else None,
            "cf_final_decision": best_plan["cf_final_decision"] if best_plan else None,
            "effort_score": best_plan["effort_score"] if best_plan else None,
            "recourse_message": msg,
        }
        plan_rows.append(row_out)
        print(
            f"  [{i + 1:02d}/{cohort.height}] row_id={row_out['row_id']} "
            f"({row_out['orig_decision_source']}) -> {status} ({time.time() - t_row:.2f}s)",
            flush=True,
        )

    plans_df = pd.DataFrame(plan_rows)
    plans_out = out_dir / "stage1_recourse_plans.csv"
    samples_out = out_dir / "sample_recourse_notices.json"
    plot_out = out_dir / "recourse_diagnostics.png"
    report_out = out_dir / "validation_report.json"

    plans_df.to_csv(plans_out, index=False)
    save_recourse_plot(plans_df, plot_out)

    status_counts = {str(k): int(v) for k, v in plans_df["recourse_status"].value_counts().items()}
    valid_df = plans_df[
        plans_df["recourse_status"].isin(["VALID_AUTO_APPROVE", "VALID_RISK_CLEARED_STILL_REFER"])
    ]
    model_cohort = plans_df[plans_df["orig_decision_source"] == "MODEL_CONFORMAL"]
    model_aa_rate = (
        round(float((model_cohort["recourse_status"] == "VALID_AUTO_APPROVE").mean()), 6)
        if not model_cohort.empty
        else None
    )

    samples: dict[str, Any] = {}
    for st in (
        "VALID_AUTO_APPROVE",
        "VALID_RISK_CLEARED_STILL_REFER",
        "POLICY_KNOCKOUT_NOT_RESOLVABLE",
        "INFEASIBLE_IN_PERMITTED_RANGE",
    ):
        sub = plans_df[plans_df["recourse_status"] == st]
        if not sub.empty:
            samples[st.lower()] = sub.iloc[0].to_dict()
    with samples_out.open("w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    elapsed_s = round(time.time() - t_start, 2)
    report: dict[str, Any] = {
        "module_name": "stage1_dice_constrained_recourse",
        "assumptions_label": str(rec_cfg["assumptions_label"]),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_s,
        "target_auto_approve_pd_max_t_low": round(t_low, 6),
        "primary_mondrian_profile": prim_profile,
        "wrapper_checks": {
            "scoring_path": "numpy_fast" if wrapper.use_numpy_path else "pandas_df",
            "fast_vs_df_parity": wrapper.fast_vs_df_parity,
            "wrapper_vs_saved_pd_max_err": round(wrapper_parity_err, 12),
            "immutable_feature_violations": immut_violations,
            "direction_violations": direction_violations,
            "actionability_audit": "PASS" if (immut_violations == 0 and direction_violations == 0) else "FAIL",
        },
        "cohort_evaluated": int(len(plans_df)),
        "status_counts": status_counts,
        "model_conformal_valid_auto_approve_rate": model_aa_rate,
        "valid_plans_medians": {
            "median_loan_reduction_pct": round(float(valid_df["loan_reduction_pct"].median()), 2) if not valid_df.empty else None,
            "median_income_increase_pct": round(float(valid_df["income_increase_pct"].median()), 2) if not valid_df.empty else None,
            "median_new_pd": round(float(valid_df["cf_pd"].median()), 6) if not valid_df.empty else None,
        },
    }

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(track_cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(track_cfg["experiment_name"])

    with mlflow.start_run(run_name="stage1_dice_constrained_recourse") as run:
        mlflow.log_params(
            {
                "method": "dice_random",
                "dice_sample_size": sample_size,
                "total_cfs": total_cfs,
                "target_t_low": round(t_low, 6),
                "features_to_vary": str(features_to_vary),
                "cohort_evaluated": int(len(plans_df)),
            }
        )
        mlflow.log_metrics(
            {
                "elapsed_seconds": elapsed_s,
                "valid_auto_approve_count": status_counts.get("VALID_AUTO_APPROVE", 0),
                "valid_refer_cleared_count": status_counts.get("VALID_RISK_CLEARED_STILL_REFER", 0),
                "infeasible_count": status_counts.get("INFEASIBLE_IN_PERMITTED_RANGE", 0),
                "no_cf_found_count": status_counts.get("NO_CF_FOUND_IN_BUDGET", 0),
                "immutable_violations": immut_violations,
                "direction_violations": direction_violations,
                "model_conformal_aa_flip_rate": model_aa_rate or 0.0,
            }
        )
        for art in (plans_out, samples_out, plot_out, report_out):
            mlflow.log_artifact(str(art))
        report["mlflow_run_id"] = str(run.info.run_id)

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    print(json.dumps(run_stage1_recourse(), indent=2))