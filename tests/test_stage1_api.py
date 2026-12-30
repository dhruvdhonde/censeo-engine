from __future__ import annotations

import polars as pl
from fastapi.testclient import TestClient

from censeo.api.app import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["feature_count"] == 15
        assert body["policy_rule_count"] >= 7


def test_batch_vs_api_exact_parity() -> None:
    clean_df = pl.read_parquet("data/processed/stage1_clean.parquet").select(
        [
            "row_id",
            "person_age",
            "person_income",
            "person_home_ownership",
            "person_emp_length",
            "loan_intent",
            "loan_amnt",
            "cb_person_default_on_file",
            "cb_person_cred_hist_length",
        ]
    )
    feat_df = pl.read_parquet("data/processed/stage1_features.parquet").select(["row_id", "any_quality_flag"])
    pol_df = pl.read_parquet("data/processed/stage1_policy/stage1_policy_decisions.parquet").select(
        ["row_id", "split", "calibrated_pd", "final_decision", "decision_source"]
    )
    aa_df = pl.read_parquet("data/processed/stage1_adverse_action/stage1_adverse_action_notices.parquet").select(
        ["row_id", "primary_reason_code"]
    )

    joined = (
        pol_df.filter(pl.col("split") == "test")
        .join(feat_df, on="row_id", how="inner")
        .join(aa_df, on="row_id", how="inner")
        .join(clean_df, on="row_id", how="inner")
        .filter(pl.col("any_quality_flag") == 0)
    )

    picks = pl.concat(
        [
            joined.filter(pl.col("final_decision") == "AUTO_APPROVE").head(2),
            joined.filter(pl.col("final_decision") == "HUMAN_REVIEW").head(2),
            joined.filter(pl.col("final_decision") == "AUTO_DECLINE").head(2),
        ]
    )
    assert picks.height == 6

    with TestClient(app) as client:
        for row in picks.iter_rows(named=True):
            req = {
                "person_age": row["person_age"],
                "person_income": row["person_income"],
                "person_home_ownership": row["person_home_ownership"],
                "person_emp_length": row["person_emp_length"],
                "loan_intent": row["loan_intent"],
                "loan_amnt": row["loan_amnt"],
                "cb_person_default_on_file": row["cb_person_default_on_file"],
                "cb_person_cred_hist_length": row["cb_person_cred_hist_length"],
                "include_venn_abers": True,
                "include_recourse": False,
            }
            resp = client.post("/v1/underwrite", json=req)
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert abs(body["model_scoring"]["calibrated_pd"] - float(row["calibrated_pd"])) < 1e-6
            assert body["decision"]["final_decision"] == row["final_decision"]
            assert body["decision"]["decision_source"] == row["decision_source"]
            assert body["adverse_action"]["primary_reason_code"] == row["primary_reason_code"]
            assert body["model_scoring"]["va_p0"] <= body["model_scoring"]["va_p1"]
            assert body["latency_ms"] >= 0.0


def test_underage_policy_knockout_ranked_first() -> None:
    req = {
        "person_age": 19,
        "person_income": 120000,
        "person_home_ownership": "OWN",
        "person_emp_length": 2.0,
        "loan_intent": "EDUCATION",
        "loan_amnt": 5000,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 2,
        "include_recourse": True,
    }
    with TestClient(app) as client:
        resp = client.post("/v1/underwrite", json=req)
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"]["final_decision"] == "AUTO_DECLINE"
        assert body["decision"]["decision_source"] == "POLICY_KNOCKOUT"
        assert body["adverse_action"]["primary_reason_code"] == "POL_MIN_AGE"
        assert body["recourse_hint"]["status"] == "POLICY_KNOCKOUT_NOT_RESOLVABLE"


def test_impossible_age_flagged_and_referred() -> None:
    req = {
        "person_age": 140,
        "person_income": 85000,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 8.0,
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_amnt": 6000,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 6,
    }
    with TestClient(app) as client:
        resp = client.post("/v1/underwrite", json=req)
        assert resp.status_code == 200
        body = resp.json()
        assert body["data_quality_flags"]["flag_bad_age"] == 1
        assert "POL_DATA_QUALITY_REVIEW" in body["policy"]["triggered_refer_codes"]


def test_invalid_loan_amount_rejected_422() -> None:
    req = {
        "person_age": 30,
        "person_income": 60000,
        "person_home_ownership": "RENT",
        "person_emp_length": 5.0,
        "loan_intent": "PERSONAL",
        "loan_amnt": -1000,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4,
    }
    with TestClient(app) as client:
        resp = client.post("/v1/underwrite", json=req)
        assert resp.status_code == 422


def test_recourse_hint_for_model_decline() -> None:
    req = {
        "person_age": 26,
        "person_income": 32000,
        "person_home_ownership": "RENT",
        "person_emp_length": 2.0,
        "loan_intent": "MEDICAL",
        "loan_amnt": 16000,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4,
        "include_recourse": True,
    }
    with TestClient(app) as client:
        resp = client.post("/v1/underwrite", json=req)
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"]["final_decision"] == "AUTO_DECLINE"
        assert body["recourse_hint"] is not None
        assert "status" in body["recourse_hint"]