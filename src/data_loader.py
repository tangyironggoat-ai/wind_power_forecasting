"""数据读取与清洗模块。

这个文件把 data_audit.py 识别出来的 sheet/字段真正读入内存，
并完成时间对齐、15 分钟频率检查、缺失值处理、异常值处理、特征构造。
训练脚本不会直接读 Excel，而是通过这里拿到干净的 DataFrame。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_audit import DataAuditError, excel_paths_from_config, run_data_audit
from src.utils import project_root


class DataProcessingError(RuntimeError):
    pass


def clean_numeric(series: pd.Series) -> pd.Series:
    """把 Excel 中的数字列转换成真正的数值。

    Excel 里常见的缺失写法有 '-'、空字符串、文本数字等；
    这里统一转成 pandas 能处理的 NaN/float。
    """
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.replace({"": pd.NA, "-": pd.NA, "--": pd.NA, "nan": pd.NA, "None": pd.NA})
    cleaned = cleaned.str.replace(",", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def parse_timestamps(series: pd.Series) -> pd.Series:
    """解析时间列。

    解析失败比例过高时直接报错，避免后续时间对齐错位。
    """
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.str.replace(r"^T\s+", "", regex=True)
    parsed = pd.to_datetime(cleaned, errors="coerce")
    if parsed.notna().mean() < 0.95:
        raise DataProcessingError("Timestamp parsing failed for more than 5% of rows. Check the configured time column.")
    return parsed


def canonical_wind_name(column: str) -> str:
    match = re.match(r"^S0?(\d+)", str(column).strip(), flags=re.IGNORECASE)
    if match:
        return f"S{int(match.group(1)):02d}"
    safe = re.sub(r"[^0-9A-Za-z_]+", "_", str(column).strip())
    return safe.strip("_") or "wind_speed"


def read_selected_frame(path: Path, sheet_name: str, header_row: int) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name=sheet_name, header=header_row, engine="openpyxl")
    frame.columns = [str(col).strip() if not pd.isna(col) else "" for col in frame.columns]
    return frame


def read_one_training_excel(path: Path, selection: dict[str, Any]) -> pd.DataFrame:
    """读取单个训练 Excel，并把风速表和功率表按 timestamp 合并。"""
    power_sel = selection["selected_power"]
    wind_sel = selection["selected_wind"]
    power = read_selected_frame(path, power_sel["sheet_name"], int(power_sel["header_row"]))
    wind = read_selected_frame(path, wind_sel["sheet_name"], int(wind_sel["header_row"]))

    power_time = power_sel["time_col"]
    wind_time = wind_sel["time_col"]
    target_col = power_sel["target_col"]
    wind_cols = wind_sel["wind_cols"]

    if power_time not in power.columns or target_col not in power.columns:
        raise DataProcessingError(f"Selected power columns not found in {path.name}. Re-run audit or set explicit mapping.")
    if wind_time not in wind.columns:
        raise DataProcessingError(f"Selected wind time column not found in {path.name}. Re-run audit or set explicit mapping.")

    power_frame = pd.DataFrame(
        {
            "timestamp": parse_timestamps(power[power_time]),
            "actual_power_mw": clean_numeric(power[target_col]),
        }
    )

    renamed_wind = {}
    wind_data = {"timestamp": parse_timestamps(wind[wind_time])}
    for col in wind_cols:
        if col not in wind.columns:
            continue
        new_name = canonical_wind_name(col)
        while new_name in renamed_wind.values():
            new_name = f"{new_name}_dup"
        renamed_wind[col] = new_name
        wind_data[new_name] = clean_numeric(wind[col])
    if len(wind_data) == 1:
        raise DataProcessingError(f"No usable wind speed columns were read from {path.name}.")

    wind_frame = pd.DataFrame(wind_data)
    merged = wind_frame.merge(power_frame, on="timestamp", how="inner")
    merged["source_file"] = path.name
    return merged


def validate_frequency(frame: pd.DataFrame, freq_minutes: int) -> dict[str, Any]:
    """检查时间序列是否为指定采样间隔。

    当前项目要求 15 分钟采样；如果检测到主频率不是 15 分钟，会停止训练。
    这是为了避免 5 分钟数据、15 分钟数据混用导致窗口含义错误。
    """
    times = frame["timestamp"].dropna().drop_duplicates().sort_values()
    if times.empty:
        raise DataProcessingError("No valid timestamps after parsing.")
    diffs = times.diff().dropna()
    if diffs.empty:
        raise DataProcessingError("Only one unique timestamp was found; cannot validate frequency.")
    expected = pd.Timedelta(minutes=freq_minutes)
    mode_diff = diffs.mode().iloc[0]
    if mode_diff != expected:
        raise DataProcessingError(
            f"Sampling interval is not {freq_minutes} minutes. Detected mode interval {mode_diff}. "
            "Fix data.freq_minutes or provide data resampling rules."
        )
    full_index = pd.date_range(times.min(), times.max(), freq=f"{freq_minutes}min")
    missing = full_index.difference(pd.DatetimeIndex(times))
    return {
        "time_start": str(times.min()),
        "time_end": str(times.max()),
        "unique_timestamps": int(len(times)),
        "expected_timestamps": int(len(full_index)),
        "missing_timestamps": int(len(missing)),
        "duplicate_timestamp_rows": int(frame.duplicated("timestamp").sum()),
        "mode_interval": str(mode_diff),
    }


def detect_capacity(config: dict[str, Any], audit: dict[str, Any]) -> float | None:
    configured = config["data"].get("capacity_mw")
    if configured is not None:
        return float(configured)
    values = [item.get("capacity_mw_detected") for item in audit["excel_files"] if item.get("capacity_mw_detected")]
    return float(values[0]) if values else None


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    """构造周期时间特征。

    用 sin/cos 表示周期，是为了让模型知道 23:45 和 00:00 很接近，
    而不是把小时 23 和小时 0 当成距离很远的两个数字。
    """
    result = frame.copy()
    minute_of_day = result["timestamp"].dt.hour * 60 + result["timestamp"].dt.minute
    day_of_year = result["timestamp"].dt.dayofyear
    result["hour_sin"] = np.sin(2 * np.pi * minute_of_day / 1440.0)
    result["hour_cos"] = np.cos(2 * np.pi * minute_of_day / 1440.0)
    result["dayofweek_sin"] = np.sin(2 * np.pi * result["timestamp"].dt.dayofweek / 7.0)
    result["dayofweek_cos"] = np.cos(2 * np.pi * result["timestamp"].dt.dayofweek / 7.0)
    result["month_sin"] = np.sin(2 * np.pi * result["timestamp"].dt.month / 12.0)
    result["month_cos"] = np.cos(2 * np.pi * result["timestamp"].dt.month / 12.0)
    result["dayofyear_sin"] = np.sin(2 * np.pi * day_of_year / 366.0)
    result["dayofyear_cos"] = np.cos(2 * np.pi * day_of_year / 366.0)
    return result


def prepare_features(frame: pd.DataFrame, config: dict[str, Any], capacity_mw: float | None) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """完成清洗、补齐、特征构造，并返回可训练的数据。

    关键原则：
    1. 功率目标缺失过高就停止，不随便训练；
    2. 风速列长时间缺失就剔除；
    3. 默认使用 aggregate 风速特征，让模型更稳定；
    4. 不使用已有预报功率、理论功率、可用功率等未来/外部信息。
    """
    data_cfg = config["data"]
    freq = int(data_cfg["freq_minutes"])
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if frame.duplicated("timestamp").any():
        duplicates = int(frame.duplicated("timestamp").sum())
        raise DataProcessingError(f"Duplicate timestamps found after merging: {duplicates}. Please deduplicate source data.")

    wind_cols = [col for col in frame.columns if col not in {"timestamp", "actual_power_mw", "source_file"}]
    if not wind_cols:
        raise DataProcessingError("No wind speed columns found after loading selected sheets.")

    quality_before = validate_frequency(frame, freq)
    full_index = pd.date_range(frame["timestamp"].min(), frame["timestamp"].max(), freq=f"{freq}min")
    frame = frame.set_index("timestamp").reindex(full_index)
    frame.index.name = "timestamp"
    frame = frame.reset_index()

    # 功率异常值处理：如果能读到装机容量，就用容量的 1.2 倍作为宽松上限。
    if capacity_mw is not None:
        frame.loc[(frame["actual_power_mw"] < 0) | (frame["actual_power_mw"] > capacity_mw * 1.2), "actual_power_mw"] = np.nan
    else:
        frame.loc[frame["actual_power_mw"] < 0, "actual_power_mw"] = np.nan

    # 风速异常值处理：负风速不合理，极大风速也先标记为缺失。
    for col in wind_cols:
        frame.loc[(frame[col] < 0) | (frame[col] > 50), col] = np.nan

    target_missing_rate = float(frame["actual_power_mw"].isna().mean())
    if target_missing_rate > float(data_cfg["max_target_missing_rate"]):
        raise DataProcessingError(
            f"Measured power missing rate is too high: {target_missing_rate:.2%}. "
            "Set a higher max_target_missing_rate only after confirming data quality."
        )

    # 统计每个风速列缺失率，缺失过高的列不进入模型。
    wind_missing = frame[wind_cols].isna().mean().sort_values(ascending=False)
    dropped_wind_cols = wind_missing[wind_missing > float(data_cfg["max_wind_missing_rate"])].index.tolist()
    used_wind_cols = [col for col in wind_cols if col not in dropped_wind_cols]
    if not used_wind_cols:
        raise DataProcessingError(
            "All wind speed columns exceeded max_wind_missing_rate. Provide cleaner data or explicit wind_cols."
        )

    interpolate_limit = int(data_cfg.get("target_interpolate_limit_steps", 4))
    # 只填补短缺口；长缺口不会被无限制插值，避免制造虚假功率曲线。
    frame["actual_power_mw"] = frame["actual_power_mw"].interpolate(limit=interpolate_limit, limit_direction="both")
    frame[used_wind_cols] = frame[used_wind_cols].interpolate(limit_direction="both").ffill().bfill()

    mode = str(data_cfg.get("feature_mode", "aggregate")).lower()
    # aggregate 模式：把多台风机风速压缩为全场统计特征，降低缺失列影响。
    if mode == "aggregate":
        frame["wind_mean"] = frame[used_wind_cols].mean(axis=1)
        frame["wind_max"] = frame[used_wind_cols].max(axis=1)
        frame["wind_min"] = frame[used_wind_cols].min(axis=1)
        frame["wind_std"] = frame[used_wind_cols].std(axis=1).fillna(0.0)
        wind_features = ["wind_mean", "wind_max", "wind_min", "wind_std"]
    elif mode == "raw":
        wind_features = used_wind_cols
    else:
        raise DataProcessingError(f"Unsupported data.feature_mode={mode}; use aggregate or raw.")

    feature_columns = ["actual_power_mw", *wind_features]
    if data_cfg.get("use_time_features", True):
        frame = add_time_features(frame)
        feature_columns.extend(
            [
                "hour_sin",
                "hour_cos",
                "dayofweek_sin",
                "dayofweek_cos",
                "month_sin",
                "month_cos",
                "dayofyear_sin",
                "dayofyear_cos",
            ]
        )

    metadata = {
        "capacity_mw": capacity_mw,
        "time_quality_before_reindex": quality_before,
        "target_missing_rate_before_interpolation": target_missing_rate,
        "wind_missing_rates_before_drop": {key: float(value) for key, value in wind_missing.items()},
        "dropped_wind_columns": dropped_wind_cols,
        "used_wind_columns": used_wind_cols,
        "feature_columns": feature_columns,
        "target_column": "actual_power_mw",
        "feature_mode": mode,
        "use_time_features": bool(data_cfg.get("use_time_features", True)),
        "excluded_fields_policy": (
            "Forecast/theoretical/available power, wind direction, temperature, pressure, humidity, and NWP fields "
            "were excluded. Only measured historical power and historical wind speed are used."
        ),
    }
    return frame, feature_columns, metadata


def load_and_prepare_data(config: dict[str, Any], output_dir: Path, audit: dict[str, Any] | None = None):
    """训练主入口调用的数据准备函数。"""
    audit = audit or run_data_audit(config, output_dir)
    paths = excel_paths_from_config(config)
    if len(paths) != len(audit["excel_files"]):
        raise DataAuditError("Audit file count does not match configured Excel file count.")

    frames = []
    for path, selection in zip(paths, audit["excel_files"]):
        frames.append(read_one_training_excel(path, selection))
    merged = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    capacity_mw = detect_capacity(config, audit)
    processed, feature_columns, metadata = prepare_features(merged, config, capacity_mw)

    min_samples = int(config["data"].get("min_effective_samples", 1000))
    valid_rows = processed[feature_columns + ["actual_power_mw"]].dropna().shape[0]
    if valid_rows < min_samples:
        raise DataProcessingError(
            f"Only {valid_rows} valid rows after processing; minimum required is {min_samples}. "
            "Check selected fields and missing-value policy."
        )

    processed_path = project_root() / "data" / "processed" / "training_frame.csv"
    processed.to_csv(processed_path, index=False, encoding="utf-8-sig")
    summary = []
    for col in ["actual_power_mw", *feature_columns]:
        if col not in processed.columns:
            continue
        numeric = pd.to_numeric(processed[col], errors="coerce")
        summary.append(
            {
                "column": col,
                "missing_count": int(numeric.isna().sum()),
                "missing_rate": float(numeric.isna().mean()),
                "min": float(numeric.min()) if numeric.notna().any() else None,
                "max": float(numeric.max()) if numeric.notna().any() else None,
                "mean": float(numeric.mean()) if numeric.notna().any() else None,
            }
        )
    pd.DataFrame(summary).to_csv(output_dir / "processed_data_summary.csv", index=False, encoding="utf-8-sig")
    return processed, feature_columns, metadata
