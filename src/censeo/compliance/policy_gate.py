from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import polars as pl
import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_single_application(
    record: dict[str, Any],
    model_action: str,
    policy_cfg: dict[str, Any],
) -> dict[str, Any]:
    if model_action not in ("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE"):
        raise ValueError(f"Unexpected model_action: {model_action}")

    rules_meta: dict[str, dict[str, Any]] = policy_cfg["rules_meta"]
    age = record.get("person_age")
    income = record.get("person_income")
    loan_amnt = record.get("loan_amnt")
    lti = record.get("loan_to_income_calc")
    prior_def = record.get("prior_default_flag")
    emp_missing = record.get("emp_length_is_missing")
    any_qflag = record.get("any_quality_flag")

    triggered_hard: list[str] = []
    triggered_refer: list[str] = []

    if age is not None and age < policy_cfg["min_age"]:
        triggered_hard.append("POL_MIN_AGE")
    if income is not None and income < policy_cfg["min_income_floor"]:
        triggered_hard.append("POL_MIN_INCOME")
    if lti is not None and lti > policy_cfg["max_lti_knockout"]:
        triggered_hard.append("POL_MAX_LTI")

    if policy_cfg.get("refer_on_data_quality_flag", True):
        if any_qflag == 1 or age is None or income is None or loan_amnt is None:
            triggered_refer.append("POL_DATA_QUALITY_REVIEW")
    if policy_cfg.get("refer_on_prior_default", True) and prior_def == 1:
        triggered_refer.append("POL_PRIOR_DEFAULT_REVIEW")
    if policy_cfg.get("refer_on_missing_emp_length", True) and emp_missing == 1:
        triggered_refer.append("POL_MISSING_EMP_VERIFY")
    if loan_amnt is not None and loan_amnt > policy_cfg["senior_review_loan_amount"]:
        triggered_refer.append("POL_LARGE_LOAN_SIGN_OFF")

    triggered_hard.sort(key=lambda c: int(rules_meta[c]["priority"]))
    triggered_refer.sort(key=lambda c: int(rules_meta[c]["priority"]))

    if triggered_hard:
        policy_status = "HARD_DECLINE"
        final_decision = "AUTO_DECLINE"
        decision_source = "POLICY_KNOCKOUT"
        primary_code: str | None = triggered_hard[0]
    elif not triggered_refer:
        policy_status = "PASS"
        final_decision = model_action
        decision_source = "MODEL_CONFORMAL"
        primary_code = None
    else:
        policy_status = "REFER"
        primary_code = triggered_refer[0]
        if model_action == "AUTO_APPROVE":
            final_decision = "HUMAN_REVIEW"
            decision_source = "POLICY_OVERRIDE_REFER"
        elif model_action == "HUMAN_REVIEW":
            final_decision = "HUMAN_REVIEW"
            decision_source = "POLICY_AND_MODEL_REVIEW"
        else:
            final_decision = "AUTO_DECLINE"
            decision_source = "MODEL_CONFORMAL_WITH_REFER_FLAG"

    primary_reason = str(rules_meta[primary_code]["reason_text"]) if primary_code else None
    all_codes = triggered_hard + triggered_refer

    return {
        "policy_status": policy_status,
        "triggered_hard_codes": triggered_hard,
        "triggered_refer_codes": triggered_refer,
        "all_triggered_codes": all_codes,
        "primary_policy_code": primary_code,
        "primary_policy_reason": primary_reason,
        "final_decision": final_decision,
        "decision_source": decision_source,
    }


def run_unit_checks(policy_cfg: dict[str, Any]) -> dict[str, str]:
    base_clean = {
        "person_age": 30,
        "person_income": 65000,
        "loan_amnt": 10000,
        "loan_to_income_calc": 0.1538,
        "prior_default_flag": 0,
        "emp_length_is_missing": 0,
        "any_quality_flag": 0,
    }
    cases = [
        ("underage_overrides_approve", {**base_clean, "person_age": 19}, "AUTO_APPROVE", "AUTO_DECLINE", "POLICY_KNOCKOUT", "POL_MIN_AGE"),
        ("high_lti_overrides_approve", {**base_clean, "loan_to_income_calc": 0.75}, "AUTO_APPROVE", "AUTO_DECLINE", "POLICY_KNOCKOUT", "POL_MAX_LTI"),
        ("prior_default_forces_refer", {**base_clean, "prior_default_flag": 1}, "AUTO_APPROVE", "HUMAN_REVIEW", "POLICY_OVERRIDE_REFER", "POL_PRIOR_DEFAULT_REVIEW"),
        ("missing_age_forces_refer", {**base_clean, "person_age": None, "any_quality_flag": 1}, "AUTO_APPROVE", "HUMAN_REVIEW", "POLICY_OVERRIDE_REFER", "POL_DATA_QUALITY_REVIEW"),
        ("clean_pass_keeps_approve", base_clean, "AUTO_APPROVE", "AUTO_APPROVE", "MODEL_CONFORMAL", None),
    ]
    for name, rec, m_act, exp_dec, exp_src, exp_code in cases:
        res = evaluate_single_application(rec, m_act, policy_cfg)
        assert res["final_decision"] == exp_dec, f"{name}: got {res['final_decision']}, expected {exp_dec}"
        assert res["decision_source"] == exp_src, f"{name}: got {res['decision_source']}, expected {exp_src}"
        assert res["primary_policy_code"] == exp_code, f"{name}: got {res['primary_policy_code']}, expected {exp_code}"
    return {"status": "PASS", "cases_verified": str(len(cases))}


def run_batch_policy(df: pl.DataFrame, model_action_col: str, policy_cfg: dict[str, Any]) -> pl.DataFrame:
    cols = [
        "row_id",
        "split",
        "loan_status",
        "calibrated_pd",
        model_action_col,
        "person_age",
        "person_income",
        "loan_amnt",
        "loan_to_income_calc",
        "prior_default_flag",
        "emp_length_is_missing",
        "any_quality_flag",
    ]
    rows_dict = df.select(cols).to_dict(as_series=False)
    n = df.height

    policy_status: list[str] = []
    hard_joined: list[str] = []
    refer_joined: list[str] = []
    primary_code: list[str | None] = []
    primary_reason: list[str | None] = []
    final_dec: list[str] = []
    dec_src: list[str] = []

    for i in range(n):
        rec = {
            "person_age": rows_dict["person_age"][i],
            "person_income": rows_dict["person_income"][i],
            "loan_amnt": rows_dict["loan_amnt"][i],
            "loan_to_income_calc": rows_dict["loan_to_income_calc"][i],
            "prior_default_flag": rows_dict["prior_default_flag"][i],
            "emp_length_is_missing": rows_dict["emp_length_is_missing"][i],
            "any_quality_flag": rows_dict["any_quality_flag"][i],
        }
        out = evaluate_single_application(rec, str(rows_dict[model_action_col][i]), policy_cfg)
        policy_status.append(out["policy_status"])
        hard_joined.append("|".join(out["triggered_hard_codes"]))
        refer_joined.append("|".join(out["triggered_refer_codes"]))
        primary_code.append(out["primary_policy_code"])
        primary_reason.append(out["primary_policy_reason"])
        final_dec.append(out["final_decision"])
        dec_src.append(out["decision_source"])

    return pl.DataFrame(
        {
            "row_id": rows_dict["row_id"],
            "split": rows_dict["split"],
            "loan_status": rows_dict["loan_status"],
            "calibrated_pd": rows_dict["calibrated_pd"],
            "model_action": rows_dict[model_action_col],
            "policy_status": policy_status,
            "triggered_hard_codes": hard_joined,
            "triggered_refer_codes": refer_joined,
            "primary_policy_code": primary_code,
            "primary_policy_reason": primary_reason,
            "final_decision": final_dec,
            "decision_source": dec_src,
        }
    )


def hash_decisions(dec_df: pl.DataFrame) -> str:
    payload = dec_df.select(["row_id", "final_decision", "decision_source", "primary_policy_code"]).sort("row_id")
    digest = hashlib.sha256()
    for row in payload.iter_rows():
        digest.update(json.dumps(row).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def summarize_actions(df_test: pl.DataFrame, col: str) -> dict[str, dict[str, Any]]:
    n_total = max(df_test.height, 1)
    out: dict[str, dict[str, Any]] = {}
    for act in ("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE"):
        sub = df_test.filter(pl.col(col) == act)
        cnt = sub.height
        dr = float(sub["loan_status"].mean()) if cnt > 0 else None
        out[act] = {
            "count": cnt,
            "share": round(cnt / n_total, 6),
            "default_rate": round(dr, 6) if dr is not None else None,
        }
    return out


def run_stage1_policy_gate(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    feat_cfg = cfg["features"]
    cal_cfg = cfg["calibration"]
    pol_cfg = cfg["policy"]
    track_cfg = cfg["tracking"]

    unit_res = run_unit_checks(pol_cfg)

    feat_path = Path(feat_cfg["output_parquet"])
    cal_path = Path(cal_cfg["output_dir"]) / "stage1_calibrated_predictions.parquet"
    out_dir = Path(pol_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not feat_path.exists() or not cal_path.exists():
        raise FileNotFoundError("Missing features or calibrated predictions parquet.")

    model_action_col = f"action_{cal_cfg['primary_mondrian_profile']}"
    feat_df = pl.read_parquet(feat_path).select(
        [
            "row_id",
            "person_age",
            "person_income",
            "loan_amnt",
            "loan_to_income_calc",
            "prior_default_flag",
            "emp_length_is_missing",
            "any_quality_flag",
        ]
    )
    cal_df = pl.read_parquet(cal_path).select(["row_id", "split", "loan_status", "calibrated_pd", model_action_col])

    joined = cal_df.join(feat_df, on="row_id", how="inner")
    if joined.height != cal_df.height or joined.height != feat_df.height:
        raise ValueError(f"Join count mismatch: joined={joined.height}, cal={cal_df.height}, feat={feat_df.height}")

    dec_df = run_batch_policy(joined, model_action_col, pol_cfg)
    dec_df_repeat = run_batch_policy(joined, model_action_col, pol_cfg)
    hash_1 = hash_decisions(dec_df)
    hash_2 = hash_decisions(dec_df_repeat)
    if hash_1 != hash_2:
        raise RuntimeError("Determinism check failed: policy gate outputs differed across identical runs.")

    test_df = dec_df.filter(pl.col("split") == "test")
    n_test = max(test_df.height, 1)

    model_only_test = summarize_actions(test_df, "model_action")
    final_test = summarize_actions(test_df, "final_decision")

    rules_meta = pol_cfg["rules_meta"]
    rule_rows: list[dict[str, Any]] = []
    for code, meta in sorted(rules_meta.items(), key=lambda kv: int(kv[1]["priority"])):
        col_name = "triggered_hard_codes" if meta["severity"] == "HARD_DECLINE" else "triggered_refer_codes"
        mask = test_df[col_name].str.split("|").list.contains(code)
        sub = test_df.filter(mask)
        cnt = sub.height
        rule_rows.append(
            {
                "rule_code": code,
                "severity": meta["severity"],
                "priority": int(meta["priority"]),
                "test_hit_count": cnt,
                "test_hit_share": round(cnt / n_test, 6),
                "test_default_rate": round(float(sub["loan_status"].mean()), 6) if cnt > 0 else None,
            }
        )
    rule_df = pd.DataFrame(rule_rows)

    matrix_df = (
        test_df.group_by(["model_action", "policy_status", "final_decision", "decision_source"])
        .agg(
            pl.len().alias("count"),
            pl.col("loan_status").mean().round(6).alias("default_rate"),
        )
        .with_columns((pl.col("count") / float(n_test)).round(6).alias("share"))
        .sort(["decision_source", "model_action", "policy_status"])
        .to_pandas()
    )

    knockout_overrode_approve = test_df.filter(
        (pl.col("model_action") == "AUTO_APPROVE") & (pl.col("decision_source") == "POLICY_KNOCKOUT")
    ).height
    refer_overrode_approve = test_df.filter(
        (pl.col("model_action") == "AUTO_APPROVE") & (pl.col("decision_source") == "POLICY_OVERRIDE_REFER")
    ).height

    dec_out = out_dir / "stage1_policy_decisions.parquet"
    rules_out = out_dir / "policy_rule_hit_rates.csv"
    matrix_out = out_dir / "decision_matrix_summary.csv"
    report_out = out_dir / "validation_report.json"

    dec_df.write_parquet(dec_out)
    rule_df.to_csv(rules_out, index=False)
    matrix_df.to_csv(matrix_out, index=False)

    report: dict[str, Any] = {
        "module_name": "stage1_deterministic_policy_gate",
        "assumptions_label": str(pol_cfg["assumptions_label"]),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "unit_checks": unit_res,
        "determinism_sha256": hash_1,
        "determinism_check": "PASS",
        "primary_model_action_col": model_action_col,
        "test_rows": test_df.height,
        "test_overrides": {
            "knockout_overrode_auto_approve": knockout_overrode_approve,
            "refer_overrode_auto_approve": refer_overrode_approve,
        },
        "test_funnel_model_only": model_only_test,
        "test_funnel_with_policy_gate": final_test,
        "rule_hit_rates_test": rule_rows,
    }

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(track_cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(track_cfg["experiment_name"])

    with mlflow.start_run(run_name="stage1_deterministic_policy_gate") as run:
        mlflow.log_params(
            {
                "min_age": pol_cfg["min_age"],
                "min_income_floor": pol_cfg["min_income_floor"],
                "max_lti_knockout": pol_cfg["max_lti_knockout"],
                "senior_review_loan_amount": pol_cfg["senior_review_loan_amount"],
                "refer_on_prior_default": pol_cfg["refer_on_prior_default"],
                "refer_on_missing_emp_length": pol_cfg["refer_on_missing_emp_length"],
                "primary_model_action_col": model_action_col,
            }
        )
        mlflow.log_metrics(
            {
                "test_knockout_overrode_aa": knockout_overrode_approve,
                "test_refer_overrode_aa": refer_overrode_approve,
                "test_final_aa_share": final_test["AUTO_APPROVE"]["share"],
                "test_final_hr_share": final_test["HUMAN_REVIEW"]["share"],
                "test_final_ad_share": final_test["AUTO_DECLINE"]["share"],
                "test_final_aa_dr": final_test["AUTO_APPROVE"]["default_rate"] or 0.0,
                "test_final_ad_dr": final_test["AUTO_DECLINE"]["default_rate"] or 0.0,
            }
        )
        for art in (rules_out, matrix_out, report_out):
            mlflow.log_artifact(str(art))
        report["mlflow_run_id"] = str(run.info.run_id)

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    print(json.dumps(run_stage1_policy_gate(), indent=2))