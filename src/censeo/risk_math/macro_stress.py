from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm


def validate_macro_config(ecl_cfg: dict[str, Any]) -> None:
    rho = float(ecl_cfg["vasicek_rho"])
    if not (0.0 < rho < 1.0):
        raise ValueError(f"vasicek_rho must lie in (0, 1), got {rho}.")

    w = ecl_cfg["macro_weights"]
    if float(w["gdp_growth_pp"]) <= 0.0:
        raise ValueError("macro_weights.gdp_growth_pp must be strictly positive.")
    if float(w["unemployment_pp"]) >= 0.0:
        raise ValueError("macro_weights.unemployment_pp must be strictly negative.")
    if float(w["policy_rate_pp"]) >= 0.0:
        raise ValueError("macro_weights.policy_rate_pp must be strictly negative.")

    scenarios = ecl_cfg["scenarios"]
    for req in ("upside", "base", "downside"):
        if req not in scenarios:
            raise ValueError(f"Missing required macro scenario: '{req}'.")

    total_w = sum(float(s["weight"]) for s in scenarios.values())
    if abs(total_w - 1.0) > 1e-9:
        raise ValueError(f"Scenario weights must sum to 1.0, got {total_w}.")


def compute_scenario_z_factors(ecl_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    validate_macro_config(ecl_cfg)
    w = ecl_cfg["macro_weights"]
    out: dict[str, dict[str, Any]] = {}

    for name, s in ecl_cfg["scenarios"].items():
        gdp = float(s["gdp_growth_pp"])
        unemp = float(s["unemployment_pp"])
        rate = float(s["policy_rate_pp"])
        z_val = (
            float(w["gdp_growth_pp"]) * gdp
            + float(w["unemployment_pp"]) * unemp
            + float(w["policy_rate_pp"]) * rate
        )
        out[str(name)] = {
            "weight": float(s["weight"]),
            "z_factor": round(float(z_val), 8),
            "deltas": {
                "gdp_growth_pp": gdp,
                "unemployment_pp": unemp,
                "policy_rate_pp": rate,
            },
        }

    if not (out["upside"]["z_factor"] > out["base"]["z_factor"] > out["downside"]["z_factor"]):
        raise ValueError(
            "Economic sign check failed: expected upside Z > base Z > downside Z."
        )
    return out


def vasicek_conditional_pd(
    pd_ttc: np.ndarray | float,
    rho: float,
    z_factor: float,
) -> np.ndarray:
    p = np.clip(np.asarray(pd_ttc, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    z_score = norm.ppf(p)
    shocked = norm.cdf((z_score - np.sqrt(rho) * float(z_factor)) / np.sqrt(1.0 - rho))
    return np.clip(shocked, 1e-6, 1.0 - 1e-6)