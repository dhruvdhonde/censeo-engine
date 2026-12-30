from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from scipy.special import expit

from censeo.compliance.adverse_action import build_group_shap_matrix
from censeo.compliance.policy_gate import evaluate_single_application
from censeo.compliance.recourse import decode_single_action, format_recourse_message
from censeo.risk_math.calibration import (
    apply_bagged_venn_abers,
    apply_platt,
    predict_mondrian_sets,
)
from censeo.risk_math.macro_stress import (
    compute_scenario_z_factors,
    vasicek_conditional_pd,
)
from censeo.risk_math.survival_ecl import (
    amortizing_ead_schedule,
    assign_sicr_stage,
    compute_term_structure_ecl,
)


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class UnderwritingEngine:
    """Thread-safe in-memory underwriting engine reusing Stage 1 artifacts."""

    def __init__(self, config_path: Path = Path("configs/stage1_config.yaml")) -> None:
        self.cfg = load_yaml(config_path)
        self.rules = self.cfg["quality_rules"]
        self.lgb_cfg = self.cfg["lgbm"]
        self.cal_cfg = self.cfg["calibration"]
        self.ecl_cfg = self.cfg["ecl"]
        self.pol_cfg = self.cfg["policy"]
        self.aa_cfg = self.cfg["adverse_action"]
        self.rec_cfg = self.cfg["recourse"]

        meta_path = Path(self.lgb_cfg["output_dir"]) / "model_metadata.json"
        bundle_path = Path(self.cal_cfg["output_dir"]) / "calibration_bundle.joblib"
        ecl_rep_path = Path(self.ecl_cfg["output_dir"]) / "validation_report.json"

        for req in (meta_path, bundle_path):
            if not req.exists():
                raise FileNotFoundError(f"Missing required artifact: {req}")

        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.booster = lgb.Booster(model_file=self.meta["model_file"])
        self.numeric_features: list[str] = list(self.meta["numeric_features"])
        self.categorical_features: list[str] = list(self.meta["categorical_features"])
        self.all_features: list[str] = list(self.meta["feature_names"])
        self.cat_levels: dict[str, list[str]] = self.meta["categorical_levels"]
        self.cat_maps: dict[str, dict[str, float]] = {
            c: {lvl: float(i) for i, lvl in enumerate(self.cat_levels[c])}
            for c in self.categorical_features
        }

        bundle = joblib.load(bundle_path)
        self.platt = bundle["platt_calibrator"]
        self.va_models = bundle["va_bag_models"]
        self.primary_profile: str = str(bundle["primary_mondrian_profile"])
        self.mondrian_thr: dict[str, float] = bundle["mondrian_thresholds"][self.primary_profile]

        self.scenarios = compute_scenario_z_factors(self.ecl_cfg)
        if ecl_rep_path.exists():
            ecl_rep = json.loads(ecl_rep_path.read_text(encoding="utf-8"))
            self.train_median_eir = float(
                ecl_rep.get("train_median_eir_used_for_imputation", self.ecl_cfg["fallback_eir"])
            )
        else:
            self.train_median_eir = float(self.ecl_cfg["fallback_eir"])

    def health_info(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": str(self.meta["model_name"]),
            "primary_mondrian_profile": self.primary_profile,
            "feature_count": len(self.all_features),
            "policy_rule_count": len(self.pol_cfg["rules_meta"]),
            "train_median_eir": round(self.train_median_eir, 6),
        }

    def _preprocess(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
        rules = self.rules
        min_work_age = float(rules["min_working_age"])

        age = float(payload["person_age"]) if payload.get("person_age") is not None else None
        inc = float(payload["person_income"]) if payload.get("person_income") is not None else None
        emp = float(payload["person_emp_length"]) if payload.get("person_emp_length") is not None else None
        amt = float(payload["loan_amnt"]) if payload.get("loan_amnt") is not None else None
        ch = (
            float(payload["cb_person_cred_hist_length"])
            if payload.get("cb_person_cred_hist_length") is not None
            else None
        )
        home = str(payload.get("person_home_ownership") or "MISSING").strip().upper()
        intent = str(payload.get("loan_intent") or "MISSING").strip().upper()
        def_str = payload.get("cb_person_default_on_file")

        bad_age = int(age is not None and (age < rules["age_min"] or age > rules["age_max"]))
        if bad_age:
            age = None

        bad_emp = int(
            emp is not None
            and (
                emp < rules["emp_length_min"]
                or emp > rules["emp_length_max"]
                or (age is not None and emp > (age - min_work_age))
            )
        )
        if bad_emp:
            emp = None

        bad_inc = int(inc is not None and inc <= rules["income_min_exclusive"])
        if bad_inc:
            inc = None

        bad_amt = int(amt is not None and amt <= rules["loan_amnt_min_exclusive"])
        if bad_amt:
            amt = None

        bad_ch = int(
            ch is not None
            and (
                ch < rules["cred_hist_min"]
                or ch > rules["cred_hist_max"]
                or (age is not None and ch > (age - min_work_age))
            )
        )
        if bad_ch:
            ch = None

        flags = {
            "flag_bad_age": bad_age,
            "flag_bad_emp_length": bad_emp,
            "flag_bad_income": bad_inc,
            "flag_bad_loan_amnt": bad_amt,
            "flag_bad_cred_hist": bad_ch,
        }
        any_qflag = int(any(flags.values()))
        prior_def = 1 if def_str == "Y" else (0 if def_str == "N" else None)
        emp_missing = int(emp is None)

        lti = (amt / inc) if (inc is not None and inc > 0.0 and amt is not None) else None
        emp_to_age = (emp / (age - min_work_age)) if (age is not None and age > min_work_age and emp is not None) else None
        ch_to_age = (ch / (age - min_work_age)) if (age is not None and age > min_work_age and ch is not None) else None
        emp_minus_ch = (emp - ch) if (emp is not None and ch is not None) else None
        surplus = (inc - amt) if (inc is not None and amt is not None) else None

        features: dict[str, Any] = {
            "person_age": age,
            "person_income": inc,
            "person_emp_length": emp,
            "loan_amnt": amt,
            "cb_person_cred_hist_length": ch,
            "prior_default_flag": prior_def,
            "emp_length_is_missing": emp_missing,
            "any_quality_flag": any_qflag,
            "loan_to_income_calc": lti,
            "emp_to_age_ratio": emp_to_age,
            "cred_hist_to_age_ratio": ch_to_age,
            "emp_minus_cred_hist": emp_minus_ch,
            "annual_surplus_proxy": surplus,
            "person_home_ownership": home,
            "loan_intent": intent,
        }
        return features, flags

    def _to_model_df(self, features: dict[str, Any]) -> pd.DataFrame:
        data: dict[str, Any] = {}
        for col in self.numeric_features:
            val = features[col]
            data[col] = np.array([np.nan if val is None else float(val)], dtype=np.float64)
        for col in self.categorical_features:
            data[col] = pd.Categorical([str(features[col])], categories=self.cat_levels[col])
        return pd.DataFrame(data)

    def _build_reasons(
        self,
        feat_contrib: np.ndarray,
        policy_res: dict[str, Any],
    ) -> dict[str, Any]:
        final_dec = str(policy_res["final_decision"])
        if final_dec == "AUTO_APPROVE":
            return {
                "notice_type": "APPROVAL",
                "reason_count": 0,
                "primary_reason_code": None,
                "primary_reason_source": None,
                "contains_protected_flag": False,
                "reasons": [],
            }

        max_reasons = int(self.aa_cfg["max_reasons"])
        rules_meta = self.pol_cfg["rules_meta"]
        feature_groups = self.aa_cfg["feature_groups"]
        gmat, gcodes = build_group_shap_matrix(feat_contrib, self.all_features, feature_groups)

        reasons: list[dict[str, Any]] = []
        pol_codes = (
            policy_res["triggered_hard_codes"]
            if policy_res["policy_status"] == "HARD_DECLINE"
            else policy_res["triggered_refer_codes"]
        )
        for pcode in pol_codes:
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

        pos_items = [
            (float(gmat[0, gi]), gcodes[gi])
            for gi in range(len(gcodes))
            if gmat[0, gi] > 0.0
        ]
        pos_items.sort(key=lambda t: t[0], reverse=True)
        for val, gcode in pos_items[: max_reasons - len(reasons)]:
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

        return {
            "notice_type": "ADVERSE_ACTION" if final_dec == "AUTO_DECLINE" else "MANUAL_REVIEW",
            "reason_count": len(reasons),
            "primary_reason_code": reasons[0]["code"] if reasons else None,
            "primary_reason_source": reasons[0]["source"] if reasons else None,
            "contains_protected_flag": any(r["protected_flag"] for r in reasons),
            "reasons": reasons,
        }

    def _estimate_ecl(
        self,
        loan_amnt: float | None,
        annual_interest_rate_pct: float | None,
        cal_pd: float,
        prior_def: int | None,
    ) -> dict[str, Any]:
        if loan_amnt is None or loan_amnt <= 0.0:
            return {"status": "UNAVAILABLE_INVALID_LOAN_AMOUNT"}

        if annual_interest_rate_pct is not None:
            eir = float(annual_interest_rate_pct) / 100.0
            eir_imputed = False
        else:
            eir = self.train_median_eir
            eir_imputed = True

        tenor = int(self.ecl_cfg["tenor_years"])
        haz_mult = [float(x) for x in self.ecl_cfg["hazard_multipliers"]]
        lgd = float(self.ecl_cfg["default_lgd"])
        rho = float(self.ecl_cfg["vasicek_rho"])

        ead_mat = amortizing_ead_schedule(np.array([loan_amnt]), np.array([eir]), tenor)
        p_arr = np.array([np.clip(cal_pd, 1e-6, 1.0 - 1e-6)])
        eir_arr = np.array([eir])
        pdef_arr = np.array([1 if prior_def == 1 else 0], dtype=np.int64)

        sim_stage = int(
            assign_sicr_stage(
                np.array([0], dtype=np.int64),
                p_arr,
                p_arr,
                self.ecl_cfg,
                prior_default_flag=pdef_arr,
                use_demo_proxy=True,
            )[0]
        )

        scen_out: dict[str, dict[str, float]] = {}
        w_12 = 0.0
        w_lt = 0.0
        for s_name, s_info in self.scenarios.items():
            p_shock = vasicek_conditional_pd(p_arr, rho, s_info["z_factor"])
            res = compute_term_structure_ecl(p_shock, haz_mult, ead_mat, eir_arr, lgd)
            e12 = float(res["ecl_12m"][0])
            elt = float(res["ecl_lifetime"][0])
            w_12 += s_info["weight"] * e12
            w_lt += s_info["weight"] * elt
            scen_out[s_name] = {
                "pd_12m": round(float(p_shock[0]), 6),
                "cpd_3y": round(float(res["cpd_lifetime"][0]), 6),
                "ecl_12m": round(e12, 2),
                "ecl_lifetime": round(elt, 2),
            }

        return {
            "assumptions_label": str(self.ecl_cfg["assumptions_label"]),
            "tenor_years": tenor,
            "lgd_assumed": lgd,
            "eir_used": round(eir, 6),
            "eir_imputed_from_train_median": eir_imputed,
            "simulated_sicr_stage": sim_stage,
            "weighted_ecl_12m": round(w_12, 2),
            "weighted_ecl_lifetime": round(w_lt, 2),
            "weighted_ecl_stage_assigned": round(w_12 if sim_stage == 1 else w_lt, 2),
            "scenarios": scen_out,
        }

    def _fast_recourse_hint(
        self,
        features: dict[str, Any],
        policy_res: dict[str, Any],
    ) -> dict[str, Any]:
        orig_amt = features["loan_amnt"]
        orig_inc = features["person_income"]
        pol_code = policy_res["primary_policy_code"]

        if orig_amt is None or orig_inc is None or orig_inc <= 0.0:
            return {
                "status": "INFEASIBLE_MISSING_CORE_FIELDS",
                "message": "Loan amount and verified income are required to compute a recourse hint.",
            }

        lo_amt = max(float(self.rec_cfg["min_loan_amount"]), orig_amt * float(self.rec_cfg["min_loan_ratio"]))
        hi_inc = orig_inc * float(self.rec_cfg["max_income_multiplier"])
        if pol_code == "POL_MIN_AGE" or (
            pol_code == "POL_MIN_INCOME" and hi_inc < float(self.pol_cfg["min_income_floor"])
        ):
            msg = format_recourse_message(
                "POLICY_KNOCKOUT_NOT_RESOLVABLE", orig_amt, orig_inc, None, None, None, pol_code
            )
            return {"status": "POLICY_KNOCKOUT_NOT_RESOLVABLE", "message": msg}

        amt_grid = np.linspace(lo_amt, orig_amt, 15)
        inc_grid = np.linspace(orig_inc, hi_inc, 15)
        aa, ii = np.meshgrid(amt_grid, inc_grid)
        cand_amt = aa.ravel()
        cand_inc = ii.ravel()
        n = cand_amt.size

        mat = np.empty((n, len(self.all_features)), dtype=np.float64)
        for j, col in enumerate(self.all_features):
            if col == "loan_amnt":
                mat[:, j] = cand_amt
            elif col == "person_income":
                mat[:, j] = cand_inc
            elif col == "loan_to_income_calc":
                mat[:, j] = cand_amt / cand_inc
            elif col == "annual_surplus_proxy":
                mat[:, j] = cand_inc - cand_amt
            elif col in self.cat_maps:
                mat[:, j] = self.cat_maps[col].get(str(features[col]), np.nan)
            else:
                v = features[col]
                mat[:, j] = np.nan if v is None else float(v)

        raw_pds = expit(self.booster.predict(mat, raw_score=True))
        cal_pds = apply_platt(self.platt, raw_pds)
        t_low = float(self.mondrian_thr["t_low"])

        feasible_idx = np.flatnonzero(cal_pds <= t_low)
        if feasible_idx.size == 0:
            msg = format_recourse_message(
                "INFEASIBLE_IN_PERMITTED_RANGE", orig_amt, orig_inc, None, None, None, pol_code
            )
            return {"status": "INFEASIBLE_IN_PERMITTED_RANGE", "message": msg}

        best: dict[str, Any] | None = None
        for idx in feasible_idx:
            c_amt = float(cand_amt[idx])
            c_inc = float(cand_inc[idx])
            c_pd = float(cal_pds[idx])
            rec = {
                "person_age": features["person_age"],
                "person_income": c_inc,
                "loan_amnt": c_amt,
                "loan_to_income_calc": c_amt / c_inc,
                "prior_default_flag": features["prior_default_flag"],
                "emp_length_is_missing": features["emp_length_is_missing"],
                "any_quality_flag": features["any_quality_flag"],
            }
            c_act = decode_single_action(predict_mondrian_sets(np.array([c_pd]), self.mondrian_thr)[0])
            c_pol = evaluate_single_application(rec, c_act, self.pol_cfg)
            if c_pol["policy_status"] == "HARD_DECLINE":
                continue
            loan_red = (orig_amt - c_amt) / max(orig_amt, 1.0) * 100.0
            inc_inc = (c_inc - orig_inc) / max(orig_inc, 1.0) * 100.0
            effort = loan_red + inc_inc
            if best is None or effort < best["effort_pct"]:
                best = {
                    "effort_pct": effort,
                    "cf_loan_amnt": round(c_amt, 2),
                    "cf_income": round(c_inc, 2),
                    "loan_reduction_pct": round(loan_red, 2),
                    "income_increase_pct": round(inc_inc, 2),
                    "cf_pd": round(c_pd, 6),
                    "cf_final_decision": c_pol["final_decision"],
                    "cf_primary_policy_code": c_pol["primary_policy_code"],
                }

        if best is None:
            msg = format_recourse_message(
                "POLICY_KNOCKOUT_NOT_RESOLVABLE", orig_amt, orig_inc, None, None, None, pol_code
            )
            return {"status": "POLICY_KNOCKOUT_NOT_RESOLVABLE", "message": msg}

        status = (
            "VALID_AUTO_APPROVE"
            if best["cf_final_decision"] == "AUTO_APPROVE"
            else "VALID_RISK_CLEARED_STILL_REFER"
        )
        msg = format_recourse_message(
            status,
            orig_amt,
            orig_inc,
            best["cf_loan_amnt"],
            best["cf_income"],
            best["cf_final_decision"],
            best["cf_primary_policy_code"],
        )
        return {
            "status": status,
            "method": "vectorized_grid_15x15",
            "cf_loan_amnt": best["cf_loan_amnt"],
            "cf_income": best["cf_income"],
            "loan_reduction_pct": best["loan_reduction_pct"],
            "income_increase_pct": best["income_increase_pct"],
            "cf_pd": best["cf_pd"],
            "cf_final_decision": best["cf_final_decision"],
            "message": msg,
        }

    def underwrite(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        features, flags = self._preprocess(payload)
        X_row = self._to_model_df(features)

        raw_margin = float(self.booster.predict(X_row, raw_score=True)[0])
        contrib = np.asarray(self.booster.predict(X_row, pred_contrib=True), dtype=np.float64)
        raw_pd = float(expit(raw_margin))
        cal_pd = float(apply_platt(self.platt, np.array([raw_pd]))[0])

        model_scoring: dict[str, Any] = {
            "model_name": str(self.meta["model_name"]),
            "raw_margin_log_odds": round(raw_margin, 6),
            "raw_pd": round(raw_pd, 6),
            "calibrated_pd": round(cal_pd, 6),
            "primary_calibrator": "platt_sigmoid",
        }
        if payload.get("include_venn_abers", True):
            va_pd, va_p0, va_p1, _ = apply_bagged_venn_abers(self.va_models, np.array([raw_pd]))
            model_scoring["va_bag_pd"] = round(float(va_pd[0]), 6)
            model_scoring["va_p0"] = round(float(va_p0[0]), 6)
            model_scoring["va_p1"] = round(float(va_p1[0]), 6)

        pis_row = predict_mondrian_sets(np.array([cal_pd]), self.mondrian_thr)[0]
        model_action = decode_single_action(pis_row)
        set_str = (
            "{0,1}"
            if (pis_row[0] and pis_row[1])
            else ("{0}" if pis_row[0] else ("{1}" if pis_row[1] else "{}"))
        )

        policy_rec = {
            "person_age": features["person_age"],
            "person_income": features["person_income"],
            "loan_amnt": features["loan_amnt"],
            "loan_to_income_calc": features["loan_to_income_calc"],
            "prior_default_flag": features["prior_default_flag"],
            "emp_length_is_missing": features["emp_length_is_missing"],
            "any_quality_flag": features["any_quality_flag"],
        }
        policy_res = evaluate_single_application(policy_rec, model_action, self.pol_cfg)
        adverse_res = self._build_reasons(contrib[:, :-1], policy_res)
        ecl_res = self._estimate_ecl(
            loan_amnt=features["loan_amnt"],
            annual_interest_rate_pct=payload.get("annual_interest_rate_pct"),
            cal_pd=cal_pd,
            prior_def=features["prior_default_flag"],
        )

        recourse_hint = None
        if payload.get("include_recourse", False) and policy_res["final_decision"] == "AUTO_DECLINE":
            recourse_hint = self._fast_recourse_hint(features, policy_res)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "decision_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "latency_ms": latency_ms,
            "model_scoring": model_scoring,
            "conformal_routing": {
                "profile": self.primary_profile,
                "t_low": round(float(self.mondrian_thr["t_low"]), 6),
                "t_high": round(float(self.mondrian_thr["t_high"]), 6),
                "prediction_set": set_str,
                "model_action": model_action,
            },
            "policy": {
                "policy_status": policy_res["policy_status"],
                "triggered_hard_codes": policy_res["triggered_hard_codes"],
                "triggered_refer_codes": policy_res["triggered_refer_codes"],
                "primary_policy_code": policy_res["primary_policy_code"],
                "primary_policy_reason": policy_res["primary_policy_reason"],
            },
            "decision": {
                "final_decision": policy_res["final_decision"],
                "decision_source": policy_res["decision_source"],
            },
            "adverse_action": adverse_res,
            "ecl_estimate": ecl_res,
            "data_quality_flags": flags,
            "recourse_hint": recourse_hint,
        }