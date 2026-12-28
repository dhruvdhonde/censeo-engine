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

from censeo.risk_math.macro_stress import (
    compute_scenario_z_factors,
    vasicek_conditional_pd,
)


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def amortizing_ead_schedule(
    principal: np.ndarray,
    eir: np.ndarray,
    tenor_years: int,
) -> np.ndarray:
    p = np.asarray(principal, dtype=np.float64)
    r = np.asarray(eir, dtype=np.float64)
    n = p.shape[0]
    ead = np.zeros((n, tenor_years), dtype=np.float64)

    annuity = np.where(
        r > 1e-10,
        p * (r * (1.0 + r) ** tenor_years) / np.maximum(((1.0 + r) ** tenor_years) - 1.0, 1e-12),
        p / float(tenor_years),
    )

    bal = p.copy()
    for t in range(tenor_years):
        ead[:, t] = bal
        bal = np.maximum(0.0, bal * (1.0 + r) - annuity)
    return ead


def compute_term_structure_ecl(
    pd_12m: np.ndarray,
    hazard_multipliers: list[float],
    ead_matrix: np.ndarray,
    eir: np.ndarray,
    lgd: float,
) -> dict[str, np.ndarray]:
    p1 = np.asarray(pd_12m, dtype=np.float64)
    mult = np.asarray(hazard_multipliers, dtype=np.float64)
    r = np.asarray(eir, dtype=np.float64)
    n, tenor = ead_matrix.shape
    if mult.shape[0] != tenor or r.shape[0] != n or p1.shape[0] != n:
        raise ValueError("Shape mismatch in term-structure ECL inputs.")

    hazards = np.clip(p1[:, None] * mult[None, :], 1e-6, 1.0 - 1e-6)
    surv_cum = np.cumprod(1.0 - hazards, axis=1)
    surv_prev = np.ones((n, tenor), dtype=np.float64)
    if tenor > 1:
        surv_prev[:, 1:] = surv_cum[:, :-1]

    mpd = surv_prev * hazards
    cpd_lifetime = 1.0 - surv_cum[:, -1]
    if not np.allclose(mpd.sum(axis=1), cpd_lifetime, atol=1e-12):
        raise ValueError("Survival identity failed: sum(MPD) != 1 - S_T.")

    years = np.arange(1, tenor + 1, dtype=np.float64)[None, :]
    discount = 1.0 / ((1.0 + r[:, None]) ** years)
    el_by_year = mpd * float(lgd) * ead_matrix * discount

    return {
        "hazards": hazards,
        "survival": surv_cum,
        "mpd": mpd,
        "cpd_lifetime": cpd_lifetime,
        "el_by_year": el_by_year,
        "ecl_12m": el_by_year[:, 0],
        "ecl_lifetime": el_by_year.sum(axis=1),
    }


def assign_sicr_stage(
    dpd: np.ndarray,
    pd_current: np.ndarray,
    pd_origination: np.ndarray,
    ecl_cfg: dict[str, Any],
    *,
    prior_default_flag: np.ndarray | None = None,
    use_demo_proxy: bool = False,
) -> np.ndarray:
    stage = np.ones(len(pd_current), dtype=np.int64)
    rel_mult = float(ecl_cfg["sicr_rel_pd_multiplier"])
    abs_inc = float(ecl_cfg["sicr_abs_pd_increase"])
    stage2_dpd = int(ecl_cfg["sicr_dpd_stage2"])
    stage3_dpd = int(ecl_cfg["sicr_dpd_stage3"])

    cond_stage2 = (
        (dpd >= stage2_dpd)
        | (pd_current >= (pd_origination * rel_mult))
        | ((pd_current - pd_origination) >= abs_inc)
    )
    if use_demo_proxy:
        pd_floor = float(ecl_cfg["demo_stage2_pd_floor"])
        cond_stage2 = cond_stage2 | (pd_current >= pd_floor)
        if prior_default_flag is not None:
            cond_stage2 = cond_stage2 | (prior_default_flag == 1)

    stage[cond_stage2] = 2
    stage[dpd >= stage3_dpd] = 3
    return stage


def run_golden_worked_example_check() -> dict[str, Any]:
    ead = np.array([[500000.0, 350000.0, 180000.0]], dtype=np.float64)
    res = compute_term_structure_ecl(
        pd_12m=np.array([0.04], dtype=np.float64),
        hazard_multipliers=[1.00, 1.25, 1.00],
        ead_matrix=ead,
        eir=np.array([0.14], dtype=np.float64),
        lgd=0.60,
    )
    el_y = res["el_by_year"][0]
    cpd = float(res["cpd_lifetime"][0])
    stage1 = float(res["ecl_12m"][0])
    stage2 = float(res["ecl_lifetime"][0])

    assert abs(el_y[0] - 10526.32) < 0.01, f"Year 1 mismatch: {el_y[0]}"
    assert abs(el_y[1] - 7756.23) < 0.01, f"Year 2 mismatch: {el_y[1]}"
    assert abs(el_y[2] - 2659.28) < 0.01, f"Year 3 mismatch: {el_y[2]}"
    assert abs(cpd - 0.12448) < 1e-6, f"Lifetime PD mismatch: {cpd}"
    assert abs(stage2 - 20941.83) < 0.01, f"Lifetime ECL mismatch: {stage2}"

    return {
        "status": "PASS",
        "currency": "INR_illustrative_worked_example",
        "year_el": [round(float(v), 2) for v in el_y],
        "lifetime_pd": round(cpd, 6),
        "stage1_12m_ecl": round(stage1, 2),
        "stage2_lifetime_ecl": round(stage2, 2),
    }


def save_ecl_plot(
    scenario_df: pd.DataFrame,
    action_df: pd.DataFrame,
    lgd_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))

    sc_order = ["upside", "base", "downside", "prob_weighted"]
    sub = scenario_df.set_index("scenario").loc[sc_order]
    x = np.arange(len(sc_order))
    w = 0.26
    b1 = axes[0].bar(x - w, sub["stage1_ecl_total"] / 1e6, w, label="Stage 1 (12m)", color="#2e8b57")
    b2 = axes[0].bar(x, sub["sim_mixed_ecl_total"] / 1e6, w, label="Simulated SICR Mix", color="#d99b00")
    b3 = axes[0].bar(x + w, sub["all_stage2_ecl_total"] / 1e6, w, label="All Stage 2 (Life)", color="#c0392b")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Upside", "Base", "Downside", "Weighted"], fontsize=8.5)
    axes[0].set_ylabel("ECL Reserve (Millions, Dataset Units)")
    axes[0].set_title("Test Portfolio ECL by Vasicek Scenario")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)

    act_order = ["AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE"]
    act_sub = action_df.set_index("action").loc[act_order]
    colors = ["#2e8b57", "#d99b00", "#c0392b"]
    xa = np.arange(len(act_order))
    bars_a = axes[1].bar(xa, act_sub["weighted_mixed_ecl_pct_of_ead"] * 100.0, width=0.5, color=colors)
    for bar, dr in zip(bars_a, act_sub["observed_default_rate"]):
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.3,
            f"{h:.1f}%\n(DR {dr*100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    axes[1].set_xticks(xa)
    axes[1].set_xticklabels(act_order, fontsize=8)
    axes[1].set_ylabel("Weighted Reserve / Exposure (%)")
    axes[1].set_title("ECL Rate by Conformal Action (Test)")
    axes[1].grid(axis="y", alpha=0.25)

    xl = np.arange(len(lgd_df))
    bars_l = axes[2].bar(xl, lgd_df["weighted_sim_mixed_ecl_total"] / 1e6, width=0.5, color="#1f4e78")
    for bar in bars_l:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, h + 0.05, f"{h:.2f}M", ha="center", va="bottom", fontsize=8)
    axes[2].set_xticks(xl)
    axes[2].set_xticklabels([f"LGD {int(round(v * 100))}%" for v in lgd_df["lgd"]])
    axes[2].set_ylabel("Weighted SICR Mix ECL (Millions)")
    axes[2].set_title("LGD Sensitivity (Test Portfolio)")
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_stage1_survival_ecl(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    ds = cfg["dataset"]
    cal_cfg = cfg["calibration"]
    ecl_cfg = cfg["ecl"]
    track_cfg = cfg["tracking"]

    golden = run_golden_worked_example_check()
    scenarios = compute_scenario_z_factors(ecl_cfg)
    rho = float(ecl_cfg["vasicek_rho"])
    tenor = int(ecl_cfg["tenor_years"])
    haz_mult = [float(x) for x in ecl_cfg["hazard_multipliers"]]
    if len(haz_mult) != tenor:
        raise ValueError("hazard_multipliers length must match tenor_years.")
    default_lgd = float(ecl_cfg["default_lgd"])
    lgd_grid = [float(x) for x in ecl_cfg["lgd_sensitivity_grid"]]
    primary_action_col = f"action_{cal_cfg['primary_mondrian_profile']}"

    clean_path = Path(ds["clean_parquet"])
    cal_preds_path = Path(cal_cfg["output_dir"]) / "stage1_calibrated_predictions.parquet"
    out_dir = Path(ecl_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not clean_path.exists() or not cal_preds_path.exists():
        raise FileNotFoundError("Missing clean parquet or calibrated predictions parquet.")

    clean_sub = pl.read_parquet(clean_path).select(
        ["row_id", "loan_amnt", "loan_int_rate", "cb_person_default_on_file"]
    )
    preds_df = pl.read_parquet(cal_preds_path)
    if clean_sub["row_id"].n_unique() != clean_sub.height:
        raise ValueError("row_id is not unique in stage1_clean.parquet.")

    joined = preds_df.join(clean_sub, on="row_id", how="left")
    if joined.height != preds_df.height:
        raise ValueError("Row count changed after joining clean loan fields.")
    if int(joined["loan_amnt"].null_count()) > 0:
        raise ValueError("Unexpected null loan_amnt values in ECL input.")

    train_rates = joined.filter(
        (pl.col("split") == "train") & pl.col("loan_int_rate").is_not_null()
    )["loan_int_rate"].to_numpy().astype(np.float64)
    if train_rates.size == 0:
        median_eir = float(ecl_cfg["fallback_eir"])
    else:
        median_eir = float(np.median(train_rates)) / 100.0
    if not (0.0 < median_eir < 1.0):
        raise ValueError(f"Expected percentage rates in raw data; got median EIR={median_eir}.")

    eir_imputed = joined["loan_int_rate"].is_null().to_numpy().astype(np.int64)
    eir_raw = joined["loan_int_rate"].to_numpy().astype(np.float64) / 100.0
    eir = np.where(np.isfinite(eir_raw) & (eir_raw > 0.0) & (eir_raw < 1.0), eir_raw, median_eir)
    principal = joined["loan_amnt"].to_numpy().astype(np.float64)
    prior_def = (
        joined.select(
            pl.when(pl.col("cb_person_default_on_file") == "Y")
            .then(1)
            .otherwise(0)
            .alias("pd_flag")
        )["pd_flag"]
        .to_numpy()
        .astype(np.int64)
    )
    pd_cal = np.clip(joined["calibrated_pd"].to_numpy().astype(np.float64), 1e-6, 1.0 - 1e-6)
    dpd_zero = np.zeros(joined.height, dtype=np.int64)

    stage_orig = assign_sicr_stage(dpd_zero, pd_cal, pd_cal, ecl_cfg, use_demo_proxy=False)
    stage_sim = assign_sicr_stage(
        dpd_zero, pd_cal, pd_cal, ecl_cfg, prior_default_flag=prior_def, use_demo_proxy=True
    )

    ead_matrix = amortizing_ead_schedule(principal, eir, tenor)
    base_res = compute_term_structure_ecl(pd_cal, haz_mult, ead_matrix, eir, default_lgd)

    scen_results: dict[str, dict[str, np.ndarray]] = {}
    for s_name, s_info in scenarios.items():
        p_shocked = vasicek_conditional_pd(pd_cal, rho, s_info["z_factor"])
        scen_results[s_name] = compute_term_structure_ecl(
            p_shocked, haz_mult, ead_matrix, eir, default_lgd
        )
        scen_results[s_name]["pd_12m"] = p_shocked

    assert np.all(scen_results["upside"]["pd_12m"] <= scen_results["base"]["pd_12m"] + 1e-12)
    assert np.all(scen_results["base"]["pd_12m"] <= scen_results["downside"]["pd_12m"] + 1e-12)

    w_ecl_12m = np.zeros(joined.height, dtype=np.float64)
    w_ecl_life = np.zeros(joined.height, dtype=np.float64)
    w_pd_12m = np.zeros(joined.height, dtype=np.float64)
    w_cpd_life = np.zeros(joined.height, dtype=np.float64)
    for s_name, s_info in scenarios.items():
        wt = s_info["weight"]
        w_ecl_12m += wt * scen_results[s_name]["ecl_12m"]
        w_ecl_life += wt * scen_results[s_name]["ecl_lifetime"]
        w_pd_12m += wt * scen_results[s_name]["pd_12m"]
        w_cpd_life += wt * scen_results[s_name]["cpd_lifetime"]

    w_ecl_sim = np.where(stage_sim == 1, w_ecl_12m, w_ecl_life)

    port_df = joined.select(
        ["row_id", "split", "loan_status", "loan_amnt", "calibrated_pd", primary_action_col]
    ).with_columns(
        pl.Series("eir", eir),
        pl.Series("eir_imputed_flag", eir_imputed),
        pl.Series("prior_default_flag", prior_def),
        pl.Series("origination_stage", stage_orig),
        pl.Series("simulated_sicr_stage", stage_sim),
        pl.Series("unshocked_pd_12m", pd_cal),
        pl.Series("unshocked_cpd_3y", base_res["cpd_lifetime"]),
        pl.Series("unshocked_ecl_12m", base_res["ecl_12m"]),
        pl.Series("unshocked_ecl_lifetime", base_res["ecl_lifetime"]),
        pl.Series("upside_ecl_12m", scen_results["upside"]["ecl_12m"]),
        pl.Series("upside_ecl_lifetime", scen_results["upside"]["ecl_lifetime"]),
        pl.Series("base_ecl_12m", scen_results["base"]["ecl_12m"]),
        pl.Series("base_ecl_lifetime", scen_results["base"]["ecl_lifetime"]),
        pl.Series("downside_ecl_12m", scen_results["downside"]["ecl_12m"]),
        pl.Series("downside_ecl_lifetime", scen_results["downside"]["ecl_lifetime"]),
        pl.Series("weighted_pd_12m", w_pd_12m),
        pl.Series("weighted_cpd_3y", w_cpd_life),
        pl.Series("weighted_ecl_12m", w_ecl_12m),
        pl.Series("weighted_ecl_lifetime", w_ecl_life),
        pl.Series("weighted_ecl_sim_mixed", w_ecl_sim),
    )

    test_mask = (joined["split"] == "test").to_numpy()
    ead_test_total = float(principal[test_mask].sum())
    sim_stage_test = stage_sim[test_mask]
    y_test = joined["loan_status"].to_numpy()[test_mask].astype(np.int64)
    actions_test = joined[primary_action_col].to_numpy()[test_mask]

    scenario_rows: list[dict[str, Any]] = []
    for s_name in ("upside", "base", "downside"):
        s_12 = scen_results[s_name]["ecl_12m"][test_mask]
        s_lt = scen_results[s_name]["ecl_lifetime"][test_mask]
        s_mix = np.where(sim_stage_test == 1, s_12, s_lt)
        scenario_rows.append(
            {
                "scenario": s_name,
                "weight": scenarios[s_name]["weight"],
                "z_factor": scenarios[s_name]["z_factor"],
                "mean_pd_12m": round(float(scen_results[s_name]["pd_12m"][test_mask].mean()), 6),
                "mean_cpd_3y": round(float(scen_results[s_name]["cpd_lifetime"][test_mask].mean()), 6),
                "stage1_ecl_total": round(float(s_12.sum()), 2),
                "stage1_ecl_pct_ead": round(float(s_12.sum() / ead_test_total), 6),
                "sim_mixed_ecl_total": round(float(s_mix.sum()), 2),
                "sim_mixed_ecl_pct_ead": round(float(s_mix.sum() / ead_test_total), 6),
                "all_stage2_ecl_total": round(float(s_lt.sum()), 2),
                "all_stage2_ecl_pct_ead": round(float(s_lt.sum() / ead_test_total), 6),
            }
        )

    w_12_t = w_ecl_12m[test_mask]
    w_lt_t = w_ecl_life[test_mask]
    w_mix_t = w_ecl_sim[test_mask]
    scenario_rows.append(
        {
            "scenario": "prob_weighted",
            "weight": 1.0,
            "z_factor": None,
            "mean_pd_12m": round(float(w_pd_12m[test_mask].mean()), 6),
            "mean_cpd_3y": round(float(w_cpd_life[test_mask].mean()), 6),
            "stage1_ecl_total": round(float(w_12_t.sum()), 2),
            "stage1_ecl_pct_ead": round(float(w_12_t.sum() / ead_test_total), 6),
            "sim_mixed_ecl_total": round(float(w_mix_t.sum()), 2),
            "sim_mixed_ecl_pct_ead": round(float(w_mix_t.sum() / ead_test_total), 6),
            "all_stage2_ecl_total": round(float(w_lt_t.sum()), 2),
            "all_stage2_ecl_pct_ead": round(float(w_lt_t.sum() / ead_test_total), 6),
        }
    )
    scenario_df = pd.DataFrame(scenario_rows)

    action_rows: list[dict[str, Any]] = []
    for act in ("AUTO_APPROVE", "HUMAN_REVIEW", "AUTO_DECLINE"):
        m = actions_test == act
        exp = float(principal[test_mask][m].sum())
        ecl_sum = float(w_mix_t[m].sum())
        action_rows.append(
            {
                "action": act,
                "count": int(m.sum()),
                "share": round(float(m.mean()), 6),
                "observed_default_rate": round(float(y_test[m].mean()), 6) if m.any() else None,
                "total_exposure": round(exp, 2),
                "weighted_stage1_ecl_total": round(float(w_12_t[m].sum()), 2),
                "weighted_mixed_ecl_total": round(ecl_sum, 2),
                "weighted_mixed_ecl_pct_of_ead": round(ecl_sum / exp, 6) if exp > 0 else 0.0,
            }
        )
    action_df = pd.DataFrame(action_rows)

    lgd_rows: list[dict[str, Any]] = []
    for lgd_val in lgd_grid:
        scale = lgd_val / default_lgd
        lgd_rows.append(
            {
                "lgd": lgd_val,
                "weighted_stage1_ecl_total": round(float((w_12_t * scale).sum()), 2),
                "weighted_sim_mixed_ecl_total": round(float((w_mix_t * scale).sum()), 2),
                "weighted_all_stage2_ecl_total": round(float((w_lt_t * scale).sum()), 2),
                "sim_mixed_ecl_pct_ead": round(float((w_mix_t * scale).sum() / ead_test_total), 6),
            }
        )
    lgd_df = pd.DataFrame(lgd_rows)

    stage2_share_test = float((sim_stage_test == 2).mean())
    cliff_ratio = float(w_lt_t.sum() / max(w_12_t.sum(), 1e-9))

    port_out = out_dir / "stage1_ecl_portfolio.parquet"
    scen_out = out_dir / "scenario_stress_summary.csv"
    act_out = out_dir / "action_bucket_ecl_summary.csv"
    lgd_out = out_dir / "lgd_sensitivity.csv"
    plot_out = out_dir / "ecl_diagnostics.png"
    report_out = out_dir / "validation_report.json"

    port_df.write_parquet(port_out)
    scenario_df.to_csv(scen_out, index=False)
    action_df.to_csv(act_out, index=False)
    lgd_df.to_csv(lgd_out, index=False)
    save_ecl_plot(scenario_df, action_df, lgd_df, plot_out)

    report: dict[str, Any] = {
        "module_name": "stage1_survival_ecl_vasicek",
        "assumptions_label": str(ecl_cfg["assumptions_label"]),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "golden_worked_example_check": golden,
        "vasicek_rho": rho,
        "scenarios": scenarios,
        "tenor_years": tenor,
        "hazard_multipliers": haz_mult,
        "default_lgd": default_lgd,
        "train_median_eir_used_for_imputation": round(median_eir, 6),
        "eir_imputed_count_total": int(eir_imputed.sum()),
        "eir_imputed_count_test": int(eir_imputed[test_mask].sum()),
        "test_portfolio": {
            "n_loans": int(test_mask.sum()),
            "total_exposure_ead_yr1": round(ead_test_total, 2),
            "unshocked_mean_pd_12m": round(float(pd_cal[test_mask].mean()), 6),
            "unshocked_stage1_ecl_total": round(float(base_res["ecl_12m"][test_mask].sum()), 2),
            "unshocked_all_stage2_ecl_total": round(float(base_res["ecl_lifetime"][test_mask].sum()), 2),
            "simulated_sicr_stage2_share": round(stage2_share_test, 6),
            "stage2_to_stage1_cliff_multiplier": round(cliff_ratio, 4),
        },
        "scenario_stress_test": scenario_rows,
        "action_bucket_ecl_test": action_rows,
        "lgd_sensitivity_test": lgd_rows,
    }

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(track_cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(track_cfg["experiment_name"])

    with mlflow.start_run(run_name="stage1_survival_ecl_vasicek") as run:
        mlflow.log_params(
            {
                "assumptions_label": ecl_cfg["assumptions_label"],
                "tenor_years": tenor,
                "hazard_multipliers": str(haz_mult),
                "default_lgd": default_lgd,
                "vasicek_rho": rho,
                "primary_action_profile": cal_cfg["primary_mondrian_profile"],
                "eir_imputed_count_total": int(eir_imputed.sum()),
            }
        )
        weighted_row = scenario_rows[-1]
        down_row = scenario_rows[2]
        up_row = scenario_rows[0]
        mlflow.log_metrics(
            {
                "test_exposure_ead": ead_test_total,
                "test_weighted_stage1_ecl": weighted_row["stage1_ecl_total"],
                "test_weighted_sim_mixed_ecl": weighted_row["sim_mixed_ecl_total"],
                "test_weighted_all_stage2_ecl": weighted_row["all_stage2_ecl_total"],
                "test_weighted_sim_mixed_ecl_pct": weighted_row["sim_mixed_ecl_pct_ead"],
                "test_upside_pd_12m": up_row["mean_pd_12m"],
                "test_downside_pd_12m": down_row["mean_pd_12m"],
                "test_sim_stage2_share": stage2_share_test,
                "test_stage2_cliff_multiplier": cliff_ratio,
            }
        )
        for art in (scen_out, act_out, lgd_out, plot_out, report_out):
            mlflow.log_artifact(str(art))
        report["mlflow_run_id"] = str(run.info.run_id)

    with report_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    print(json.dumps(run_stage1_survival_ecl(), indent=2))