from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LoanApplicationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    person_age: int | None = Field(default=None, ge=0, le=150)
    person_income: float | None = Field(default=None, ge=0)
    person_home_ownership: str = Field(..., min_length=1, max_length=40)
    person_emp_length: float | None = Field(default=None, ge=0, le=100)
    loan_intent: str = Field(..., min_length=1, max_length=40)
    loan_amnt: float = Field(..., gt=0)
    cb_person_default_on_file: str | None = Field(default=None)
    cb_person_cred_hist_length: int | None = Field(default=None, ge=0, le=100)
    annual_interest_rate_pct: float | None = Field(default=None, gt=0, lt=100)
    include_venn_abers: bool = True
    include_recourse: bool = False

    @field_validator("person_home_ownership", "loan_intent")
    @classmethod
    def _normalize_upper(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not cleaned:
            raise ValueError("Category value cannot be blank.")
        return cleaned

    @field_validator("cb_person_default_on_file")
    @classmethod
    def _normalize_default_flag(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().upper()
        if cleaned == "":
            return None
        if cleaned not in {"Y", "N"}:
            raise ValueError("cb_person_default_on_file must be 'Y', 'N', or null.")
        return cleaned


class ReasonItem(BaseModel):
    source: str
    code: str
    reason: str
    shap_log_odds: float | None = None
    protected_flag: bool = False


class UnderwriteResponse(BaseModel):
    decision_id: str
    timestamp_utc: str
    latency_ms: float
    model_scoring: dict[str, Any]
    conformal_routing: dict[str, Any]
    policy: dict[str, Any]
    decision: dict[str, Any]
    adverse_action: dict[str, Any]
    ecl_estimate: dict[str, Any]
    data_quality_flags: dict[str, int]
    recourse_hint: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str
    model_name: str
    primary_mondrian_profile: str
    feature_count: int
    policy_rule_count: int
    train_median_eir: float