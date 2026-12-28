from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import yaml

INT_COLUMNS = (
    "person_age",
    "person_income",
    "loan_amnt",
    "loan_status",
    "cb_person_cred_hist_length",
)
FLOAT_COLUMNS = (
    "person_emp_length",
    "loan_int_rate",
    "loan_percent_income",
)
STR_COLUMNS = (
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_stage1_ingestion(config_path: Path = Path("configs/stage1_config.yaml")) -> dict[str, Any]:
    cfg = load_config(config_path)
    ds = cfg["dataset"]
    rules = cfg["quality_rules"]
    expected_cols: list[str] = cfg["schema"]["expected_columns"]
    target_col: str = ds["target_col"]

    raw_path = Path(ds["raw_csv"])
    clean_path = Path(ds["clean_parquet"])
    audit_path = Path(ds["audit_json"])

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {raw_path}")

    raw_hash = sha256_file(raw_path)
    df = pl.read_csv(
        raw_path,
        null_values=["", "NA", "N/A", "null", "NULL", "None"],
        infer_schema_length=10000,
    )

    missing_cols = sorted(set(expected_cols) - set(df.columns))
    extra_cols = sorted(set(df.columns) - set(expected_cols))
    if missing_cols:
        raise ValueError(f"Schema check failed. Missing columns: {missing_cols}")

    rows_raw = df.height

    cast_exprs: list[pl.Expr] = []
    for col in INT_COLUMNS:
        cast_exprs.append(pl.col(col).cast(pl.Int64, strict=False))
    for col in FLOAT_COLUMNS:
        cast_exprs.append(pl.col(col).cast(pl.Float64, strict=False).fill_nan(None))
    for col in STR_COLUMNS:
        cast_exprs.append(pl.col(col).cast(pl.String).str.strip_chars().str.to_uppercase())
    df = df.with_columns(cast_exprs)

    invalid_target = (
        pl.col(target_col).is_null() | (~pl.col(target_col).is_in([0, 1]))
    ).fill_null(True)
    dropped_invalid_target = int(df.select(invalid_target.cast(pl.Int64).sum()).item())
    df = df.filter(~invalid_target)

    dropped_duplicates = 0
    if rules.get("drop_exact_duplicates", True):
        before_dedup = df.height
        df = df.unique(maintain_order=True)
        dropped_duplicates = before_dedup - df.height

    nulls_before = {col: int(df[col].null_count()) for col in expected_cols}

    min_work_age = rules["min_working_age"]
    bad_age = (
        pl.col("person_age").is_not_null()
        & ((pl.col("person_age") < rules["age_min"]) | (pl.col("person_age") > rules["age_max"]))
    ).fill_null(False)

    age_is_valid = (pl.col("person_age").is_not_null() & (~bad_age)).fill_null(False)

    bad_emp_length = (
        pl.col("person_emp_length").is_not_null()
        & (
            (pl.col("person_emp_length") < rules["emp_length_min"])
            | (pl.col("person_emp_length") > rules["emp_length_max"])
            | (age_is_valid & (pl.col("person_emp_length") > (pl.col("person_age") - min_work_age)))
        )
    ).fill_null(False)

    bad_income = (
        pl.col("person_income").is_not_null()
        & (pl.col("person_income") <= rules["income_min_exclusive"])
    ).fill_null(False)

    bad_loan_amnt = (
        pl.col("loan_amnt").is_not_null()
        & (pl.col("loan_amnt") <= rules["loan_amnt_min_exclusive"])
    ).fill_null(False)

    bad_int_rate = (
        pl.col("loan_int_rate").is_not_null()
        & (
            (pl.col("loan_int_rate") < rules["int_rate_min"])
            | (pl.col("loan_int_rate") > rules["int_rate_max"])
        )
    ).fill_null(False)

    bad_percent_income = (
        pl.col("loan_percent_income").is_not_null()
        & (
            (pl.col("loan_percent_income") < rules["percent_income_min"])
            | (pl.col("loan_percent_income") > rules["percent_income_max"])
        )
    ).fill_null(False)

    bad_cred_hist = (
        pl.col("cb_person_cred_hist_length").is_not_null()
        & (
            (pl.col("cb_person_cred_hist_length") < rules["cred_hist_min"])
            | (pl.col("cb_person_cred_hist_length") > rules["cred_hist_max"])
            | (
                age_is_valid
                & (pl.col("cb_person_cred_hist_length") > (pl.col("person_age") - min_work_age))
            )
        )
    ).fill_null(False)

    df = df.with_columns(
        bad_age.cast(pl.UInt8).alias("flag_bad_age"),
        bad_emp_length.cast(pl.UInt8).alias("flag_bad_emp_length"),
        bad_income.cast(pl.UInt8).alias("flag_bad_income"),
        bad_loan_amnt.cast(pl.UInt8).alias("flag_bad_loan_amnt"),
        bad_int_rate.cast(pl.UInt8).alias("flag_bad_int_rate"),
        bad_percent_income.cast(pl.UInt8).alias("flag_bad_percent_income"),
        bad_cred_hist.cast(pl.UInt8).alias("flag_bad_cred_hist"),
    )

    df = df.with_columns(
        pl.when(pl.col("flag_bad_age") == 1).then(None).otherwise(pl.col("person_age")).alias("person_age"),
        pl.when(pl.col("flag_bad_emp_length") == 1).then(None).otherwise(pl.col("person_emp_length")).alias("person_emp_length"),
        pl.when(pl.col("flag_bad_income") == 1).then(None).otherwise(pl.col("person_income")).alias("person_income"),
        pl.when(pl.col("flag_bad_loan_amnt") == 1).then(None).otherwise(pl.col("loan_amnt")).alias("loan_amnt"),
        pl.when(pl.col("flag_bad_int_rate") == 1).then(None).otherwise(pl.col("loan_int_rate")).alias("loan_int_rate"),
        pl.when(pl.col("flag_bad_percent_income") == 1).then(None).otherwise(pl.col("loan_percent_income")).alias("loan_percent_income"),
        pl.when(pl.col("flag_bad_cred_hist") == 1).then(None).otherwise(pl.col("cb_person_cred_hist_length")).alias("cb_person_cred_hist_length"),
    )

    if df.height == 0:
        raise ValueError("Dataset is empty after quality gate.")

    df = df.with_row_index("row_id")

    flag_cols = [
        "flag_bad_age",
        "flag_bad_emp_length",
        "flag_bad_income",
        "flag_bad_loan_amnt",
        "flag_bad_int_rate",
        "flag_bad_percent_income",
        "flag_bad_cred_hist",
    ]
    flagged_counts = {col: int(df.select(pl.col(col).cast(pl.Int64).sum()).item()) for col in flag_cols}
    nulls_after = {col: int(df[col].null_count()) for col in expected_cols}
    default_rate = float(df.select(pl.col(target_col).mean()).item())

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    df.write_parquet(clean_path)

    report: dict[str, Any] = {
        "dataset_name": ds["name"],
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "raw_csv": str(raw_path),
        "raw_file_sha256": raw_hash,
        "clean_parquet": str(clean_path),
        "rows_raw": rows_raw,
        "dropped_invalid_target_rows": dropped_invalid_target,
        "dropped_exact_duplicate_rows": dropped_duplicates,
        "rows_clean": df.height,
        "columns_total_clean": df.width,
        "extra_raw_columns": extra_cols,
        "default_rate": round(default_rate, 6),
        "flagged_and_nulled_counts": flagged_counts,
        "nulls_before_rules": nulls_before,
        "nulls_after_rules": nulls_after,
        "post_underwriting_excluded_by_default": cfg["leakage_guard"]["post_underwriting_columns"],
    }

    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    summary = run_stage1_ingestion()
    print(json.dumps(summary, indent=2))