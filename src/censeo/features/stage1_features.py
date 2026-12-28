from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from sklearn.model_selection import train_test_split

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "prior_default_flag",
    "emp_length_is_missing",
    "any_quality_flag",
    "loan_to_income_calc",
    "percent_income_gap",
    "income_per_loan_dollar",
    "emp_to_age_ratio",
    "cred_hist_to_age_ratio",
    "emp_minus_cred_hist",
    "annual_surplus_proxy",
    "log_person_income",
    "log_loan_amnt",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
]

APP_TIME_QUALITY_FLAGS = [
    "flag_bad_age",
    "flag_bad_emp_length",
    "flag_bad_income",
    "flag_bad_loan_amnt",
    "flag_bad_percent_income",
    "flag_bad_cred_hist",
]


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_stage1_features(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    cfg = load_config(config_path)
    ds = cfg["dataset"]
    rules = cfg["quality_rules"]
    feat_cfg = cfg["features"]
    split_cfg = cfg["split"]

    target_col: str = ds["target_col"]
    clean_path = Path(ds["clean_parquet"])
    out_parquet = Path(feat_cfg["output_parquet"])
    contract_path = Path(feat_cfg["contract_json"])
    min_work_age = float(rules["min_working_age"])

    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["val_ratio"])
    cal_ratio = float(split_cfg["cal_ratio"])
    test_ratio = float(split_cfg["test_ratio"])
    seed = int(split_cfg["seed"])

    if abs((train_ratio + val_ratio + cal_ratio + test_ratio) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0.")

    if not clean_path.exists():
        raise FileNotFoundError(f"Clean parquet not found: {clean_path}")

    df = pl.read_parquet(clean_path)

    any_flag_sum = sum(pl.col(c).cast(pl.Int16) for c in APP_TIME_QUALITY_FLAGS)

    df = df.with_columns(
        pl.col("person_home_ownership").fill_null("MISSING"),
        pl.col("loan_intent").fill_null("MISSING"),
        pl.when(pl.col("cb_person_default_on_file") == "Y")
        .then(1)
        .when(pl.col("cb_person_default_on_file") == "N")
        .then(0)
        .otherwise(None)
        .cast(pl.Int8)
        .alias("prior_default_flag"),
        pl.col("person_emp_length").is_null().cast(pl.UInt8).alias("emp_length_is_missing"),
        (any_flag_sum > 0).cast(pl.UInt8).alias("any_quality_flag"),
        pl.when(pl.col("person_income").is_not_null() & (pl.col("person_income") > 0) & pl.col("loan_amnt").is_not_null())
        .then(pl.col("loan_amnt") / pl.col("person_income"))
        .otherwise(None)
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("loan_to_income_calc"),
        pl.when(pl.col("loan_amnt").is_not_null() & (pl.col("loan_amnt") > 0) & pl.col("person_income").is_not_null())
        .then(pl.col("person_income") / pl.col("loan_amnt"))
        .otherwise(None)
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("income_per_loan_dollar"),
        pl.when(pl.col("person_age").is_not_null() & (pl.col("person_age") > min_work_age) & pl.col("person_emp_length").is_not_null())
        .then(pl.col("person_emp_length") / (pl.col("person_age") - min_work_age))
        .otherwise(None)
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("emp_to_age_ratio"),
        pl.when(pl.col("person_age").is_not_null() & (pl.col("person_age") > min_work_age) & pl.col("cb_person_cred_hist_length").is_not_null())
        .then(pl.col("cb_person_cred_hist_length") / (pl.col("person_age") - min_work_age))
        .otherwise(None)
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("cred_hist_to_age_ratio"),
        (pl.col("person_emp_length") - pl.col("cb_person_cred_hist_length"))
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("emp_minus_cred_hist"),
        (pl.col("person_income") - pl.col("loan_amnt"))
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("annual_surplus_proxy"),
        pl.when(pl.col("person_income").is_not_null() & (pl.col("person_income") > 0))
        .then(pl.col("person_income").cast(pl.Float64).log())
        .otherwise(None)
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("log_person_income"),
        pl.when(pl.col("loan_amnt").is_not_null() & (pl.col("loan_amnt") > 0))
        .then(pl.col("loan_amnt").cast(pl.Float64).log())
        .otherwise(None)
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("log_loan_amnt"),
    )

    df = df.with_columns(
        (pl.col("loan_percent_income") - pl.col("loan_to_income_calc"))
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("percent_income_gap")
    )

    all_model_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    forbidden = set(cfg["leakage_guard"]["post_underwriting_columns"]) | {
        target_col,
        "row_id",
        "split",
        "flag_bad_int_rate",
    }
    leaked = sorted(forbidden & set(all_model_features))
    if leaked:
        raise ValueError(f"Leakage guard failed. Forbidden columns in features: {leaked}")

    for col in NUMERIC_FEATURES:
        if df.schema[col] in (pl.Float32, pl.Float64):
            inf_count = int(df.select(pl.col(col).is_infinite().fill_null(False).cast(pl.Int64).sum()).item())
            if inf_count > 0:
                raise ValueError(f"Feature {col} contains {inf_count} infinite values.")

    pos = np.arange(df.height)
    y = df[target_col].to_numpy()

    pos_temp, pos_test = train_test_split(pos, test_size=test_ratio, stratify=y, random_state=seed)
    pos_train_val, pos_cal = train_test_split(
        pos_temp,
        test_size=cal_ratio / (1.0 - test_ratio),
        stratify=y[pos_temp],
        random_state=seed,
    )
    pos_train, pos_val = train_test_split(
        pos_train_val,
        test_size=val_ratio / (train_ratio + val_ratio),
        stratify=y[pos_train_val],
        random_state=seed,
    )

    parts = {
        "train": set(pos_train.tolist()),
        "val": set(pos_val.tolist()),
        "cal": set(pos_cal.tolist()),
        "test": set(pos_test.tolist()),
    }
    union_size = sum(len(s) for s in parts.values())
    distinct_size = len(set().union(*parts.values()))
    if union_size != df.height or distinct_size != df.height:
        raise ValueError("Split integrity check failed: overlap or missing rows.")

    split_arr = np.full(df.height, "", dtype=object)
    split_arr[pos_train] = "train"
    split_arr[pos_val] = "val"
    split_arr[pos_cal] = "cal"
    split_arr[pos_test] = "test"

    out_df = df.with_columns(pl.Series("split", split_arr.tolist(), dtype=pl.String)).select(
        ["row_id", "split", target_col, *all_model_features]
    )

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(out_parquet)

    split_counts: dict[str, int] = {}
    split_default_rates: dict[str, float] = {}
    for name in ("train", "val", "cal", "test"):
        sub = out_df.filter(pl.col("split") == name)
        split_counts[name] = sub.height
        split_default_rates[name] = round(float(sub.select(pl.col(target_col).mean()).item()), 6)

    null_counts = {col: int(out_df[col].null_count()) for col in all_model_features}

    contract: dict[str, Any] = {
        "dataset_name": ds["name"],
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_clean_parquet": str(clean_path),
        "output_features_parquet": str(out_parquet),
        "target_col": target_col,
        "id_col": "row_id",
        "split_col": "split",
        "split_method": "stratified_random_stage1_no_timestamp",
        "split_seed": seed,
        "rows_total": out_df.height,
        "split_counts": split_counts,
        "split_default_rates": split_default_rates,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_model_features": all_model_features,
        "excluded_leakage_columns": cfg["leakage_guard"]["post_underwriting_columns"],
        "feature_null_counts": null_counts,
    }

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2)

    return contract


if __name__ == "__main__":
    summary = build_stage1_features()
    print(json.dumps(summary, indent=2))