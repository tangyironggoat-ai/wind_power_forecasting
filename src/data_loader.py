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


def read_turbine_metadata(path: Path) -> pd.DataFrame:
    """读取“风机信息”sheet 中的静态空间信息。

    这些字段不是未来泄漏信息，而是风机本身的固定属性；
    raw 风速模式下可以用它们构造空间增强特征，避免浪费经纬度、海拔、容量等信息。
    """
    workbook = pd.ExcelFile(path, engine="openpyxl")
    sheet_name = next((sheet for sheet in workbook.sheet_names if "风机信息" in str(sheet)), None)
    if sheet_name is None:
        return pd.DataFrame()

    frame = pd.read_excel(path, sheet_name=sheet_name, header=0, engine="openpyxl").dropna(how="all")
    if "风机编号" not in frame.columns:
        return pd.DataFrame()

    result = pd.DataFrame({"turbine_id": frame["风机编号"].map(canonical_wind_name)})
    numeric_columns = {
        "单机容量（千瓦）": "capacity_kw",
        "额定风速（m/s）": "rated_wind_speed",
        "叶轮直径（米）": "rotor_diameter_m",
        "轮毂高度（米）": "hub_height_m",
        "切入风速（m/s）": "cut_in_wind_speed",
        "切出风速（m/s）": "cut_out_wind_speed",
        "经度": "longitude",
        "纬度": "latitude",
        "海拔（米）": "elevation_m",
    }
    for source, target in numeric_columns.items():
        if source in frame.columns:
            result[target] = clean_numeric(frame[source])
    if "是否样板机" in frame.columns:
        result["is_sample_turbine"] = frame["是否样板机"].astype("string").str.strip().eq("是")
    if "是否参与预测" in frame.columns:
        result["participates_prediction"] = frame["是否参与预测"].astype("string").str.strip().eq("是")
    if "风机型号" in frame.columns:
        result["model"] = frame["风机型号"].astype("string").str.strip()

    return result.dropna(subset=["turbine_id"]).drop_duplicates("turbine_id").reset_index(drop=True)


def combine_turbine_metadata(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """合并多个年份工作簿中的风机静态信息，并记录不一致项。"""
    usable = [frame for frame in frames if not frame.empty]
    if not usable:
        return pd.DataFrame(), []
    combined = pd.concat(usable, ignore_index=True)
    conflicts = []
    check_columns = [
        "capacity_kw",
        "rated_wind_speed",
        "rotor_diameter_m",
        "hub_height_m",
        "cut_in_wind_speed",
        "cut_out_wind_speed",
        "longitude",
        "latitude",
        "elevation_m",
        "is_sample_turbine",
        "participates_prediction",
    ]
    for turbine_id, group in combined.groupby("turbine_id"):
        for column in check_columns:
            if column not in group.columns:
                continue
            values = group[column].dropna().unique()
            if len(values) > 1:
                conflicts.append({"turbine_id": turbine_id, "column": column, "values": [str(value) for value in values]})
    return combined.drop_duplicates("turbine_id", keep="first").reset_index(drop=True), conflicts


def dataframe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """把 DataFrame 转成严格 JSON 友好的记录，避免 NaN 写入元数据。"""
    records = []
    for item in frame.to_dict(orient="records"):
        clean_item = {}
        for key, value in item.items():
            if pd.isna(value):
                clean_item[key] = None
            elif isinstance(value, np.generic):
                clean_item[key] = value.item()
            else:
                clean_item[key] = value
        records.append(clean_item)
    return records


def add_turbine_static_features(
    frame: pd.DataFrame,
    wind_cols: list[str],
    turbine_metadata: pd.DataFrame | None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """基于风机静态信息构造空间增强特征。

    raw 模式已经保留了 S01/S02/... 的独立风速；这里再补充容量加权风速、
    风速强区的经纬度/海拔中心、样板机平均风速等特征，让模型显式看到空间差异。
    """
    if turbine_metadata is None or turbine_metadata.empty:
        return frame, [], {"enabled": False, "reason": "no turbine metadata found"}

    metadata = turbine_metadata.set_index("turbine_id", drop=False)
    usable_cols = [col for col in wind_cols if col in frame.columns and col in metadata.index]
    missing_metadata_cols = [col for col in wind_cols if col in frame.columns and col not in metadata.index]
    if not usable_cols:
        return frame, [], {"enabled": False, "reason": "no wind columns matched turbine metadata"}

    result = frame.copy()
    wind_values = result[usable_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    feature_columns: list[str] = []

    def add_capacity_weighted_wind() -> None:
        if "capacity_kw" not in metadata.columns:
            return
        weights = pd.to_numeric(metadata.loc[usable_cols, "capacity_kw"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(weights) & (weights > 0)
        if not valid.any():
            return
        normalized = weights[valid] / weights[valid].sum()
        result["capacity_weighted_wind_mean"] = wind_values[:, valid] @ normalized
        feature_columns.append("capacity_weighted_wind_mean")

    def add_wind_weighted_static(column: str, output_column: str) -> None:
        if column not in metadata.columns:
            return
        values = pd.to_numeric(metadata.loc[usable_cols, column], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values)
        if not valid.any():
            return
        local_wind = np.nan_to_num(wind_values[:, valid], nan=0.0)
        denominator = local_wind.sum(axis=1)
        numerator = local_wind @ values[valid]
        fallback = float(np.nanmean(values[valid]))
        result[output_column] = np.divide(
            numerator,
            denominator,
            out=np.full(len(result), fallback, dtype=float),
            where=denominator > 0,
        )
        feature_columns.append(output_column)

    add_capacity_weighted_wind()
    add_wind_weighted_static("longitude", "wind_longitude_weighted_mean")
    add_wind_weighted_static("latitude", "wind_latitude_weighted_mean")
    add_wind_weighted_static("elevation_m", "wind_elevation_weighted_mean")

    if "is_sample_turbine" in metadata.columns:
        sample_mask = metadata.loc[usable_cols, "is_sample_turbine"].fillna(False).astype(bool).to_numpy()
        if sample_mask.any():
            result["sample_turbine_wind_mean"] = pd.DataFrame(wind_values[:, sample_mask]).mean(axis=1).to_numpy()
            feature_columns.append("sample_turbine_wind_mean")

    details = {
        "enabled": bool(feature_columns),
        "matched_wind_columns": usable_cols,
        "missing_metadata_columns": missing_metadata_cols,
        "generated_columns": feature_columns,
    }
    return result, feature_columns, details


def turbine_distance_km(metadata: pd.DataFrame, target_col: str, donor_cols: list[str]) -> np.ndarray:
    """计算目标风机到候选风机的近似空间距离。"""
    target = metadata.loc[target_col]
    donors = metadata.loc[donor_cols]
    mean_lat = np.deg2rad(float(pd.concat([donors["latitude"], pd.Series([target["latitude"]])]).mean()))
    lon_scale = 111.0 * np.cos(mean_lat)
    dx = (pd.to_numeric(donors["longitude"], errors="coerce").to_numpy(dtype=float) - float(target["longitude"])) * lon_scale
    dy = (pd.to_numeric(donors["latitude"], errors="coerce").to_numpy(dtype=float) - float(target["latitude"])) * 111.0
    dz = (pd.to_numeric(donors["elevation_m"], errors="coerce").to_numpy(dtype=float) - float(target["elevation_m"])) / 1000.0
    distance = np.sqrt(dx**2 + dy**2 + dz**2)
    return np.where(np.isfinite(distance) & (distance > 0), distance, np.nan)


def impute_wind_missing_spatial(
    frame: pd.DataFrame,
    wind_cols: list[str],
    turbine_metadata: pd.DataFrame | None,
    k_neighbors: int = 4,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """保留所有风机列，并用空间邻近风机填补缺失风速。"""
    result = frame.copy()
    for col in wind_cols:
        if col not in result.columns:
            result[col] = np.nan
        result[col] = pd.to_numeric(result[col], errors="coerce")

    original_missing = result[wind_cols].isna()
    flag_columns = []
    imputed_counts = {}
    fallback_counts = {}

    metadata = pd.DataFrame() if turbine_metadata is None else turbine_metadata
    if not metadata.empty:
        metadata = metadata.set_index("turbine_id", drop=False)
    required = {"longitude", "latitude", "elevation_m"}
    usable_cols = [col for col in wind_cols if not metadata.empty and col in metadata.index and required.issubset(metadata.columns)]

    for col in wind_cols:
        missing_mask = original_missing[col]
        flag_col = f"{col}_missing_flag"
        if missing_mask.any():
            result[flag_col] = missing_mask.astype("float32")
            flag_columns.append(flag_col)
        imputed_counts[col] = int(missing_mask.sum())
        if not missing_mask.any():
            fallback_counts[col] = 0
            continue

        donor_cols = [candidate for candidate in usable_cols if candidate != col]
        if col in usable_cols and donor_cols:
            distances = turbine_distance_km(metadata, col, donor_cols)
            valid_distance = np.isfinite(distances)
            donor_cols = [donor for donor, valid in zip(donor_cols, valid_distance) if valid]
            distances = distances[valid_distance]
            if donor_cols:
                order = np.argsort(distances)
                keep = order[: max(1, min(int(k_neighbors), len(order)))]
                donor_cols = [donor_cols[index] for index in keep]
                weights = 1.0 / np.maximum(distances[keep], 1e-6)
                donor_values = result.loc[missing_mask, donor_cols].to_numpy(dtype=float)
                valid_values = np.isfinite(donor_values)
                weighted = np.where(valid_values, donor_values * weights, 0.0)
                denominator = np.where(valid_values, weights, 0.0).sum(axis=1)
                estimate = np.divide(
                    weighted.sum(axis=1),
                    denominator,
                    out=np.full(missing_mask.sum(), np.nan, dtype=float),
                    where=denominator > 0,
                )
                result.loc[missing_mask, col] = estimate

        still_missing = result[col].isna()
        fallback_counts[col] = int(still_missing.sum())
        if still_missing.any():
            row_mean = result.loc[still_missing, wind_cols].mean(axis=1)
            result.loc[still_missing, col] = row_mean
            result[col] = result[col].interpolate(limit_direction="both").ffill().bfill()

    details = {
        "strategy": "spatial_impute_with_flags",
        "k_neighbors": int(k_neighbors),
        "wind_columns": wind_cols,
        "flag_columns": flag_columns,
        "imputed_counts": imputed_counts,
        "fallback_counts_before_row_mean": fallback_counts,
    }
    return result, flag_columns, details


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


def prepare_features(
    frame: pd.DataFrame,
    config: dict[str, Any],
    capacity_mw: float | None,
    turbine_metadata: pd.DataFrame | None = None,
    turbine_metadata_conflicts: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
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

    mode = str(data_cfg.get("feature_mode", "aggregate")).lower()
    # 统计每个风速列缺失率。普通 raw/aggregate 会剔除长缺失列；
    # raw_spatial_impute 会保留所有风机列，再用空间邻近风机插补并加缺失标记；
    # raw_drop_missing_windows 会保留所有风机列和 NaN，让滑动窗口阶段跳过缺失窗口。
    wind_missing = frame[wind_cols].isna().mean().sort_values(ascending=False)
    if mode in {"raw_spatial_impute", "raw_drop_missing_windows"}:
        dropped_wind_cols = []
        used_wind_cols = wind_cols
    else:
        dropped_wind_cols = wind_missing[wind_missing > float(data_cfg["max_wind_missing_rate"])].index.tolist()
        used_wind_cols = [col for col in wind_cols if col not in dropped_wind_cols]
    if not used_wind_cols:
        raise DataProcessingError(
            "All wind speed columns exceeded max_wind_missing_rate. Provide cleaner data or explicit wind_cols."
        )

    interpolate_limit = int(data_cfg.get("target_interpolate_limit_steps", 4))
    # 只填补短缺口；长缺口不会被无限制插值，避免制造虚假功率曲线。
    frame["actual_power_mw"] = frame["actual_power_mw"].interpolate(limit=interpolate_limit, limit_direction="both")
    wind_missing_flag_columns: list[str] = []
    wind_imputation_details: dict[str, Any] = {"strategy": "drop_high_missing_then_time_fill"}
    if mode == "raw_spatial_impute":
        frame, wind_missing_flag_columns, wind_imputation_details = impute_wind_missing_spatial(
            frame,
            used_wind_cols,
            turbine_metadata,
            k_neighbors=int(data_cfg.get("spatial_impute_k_neighbors", 4)),
        )
    elif mode == "raw_drop_missing_windows":
        wind_imputation_details = {
            "strategy": "keep_missing_values_and_drop_windows",
            "note": "Wind-speed NaN values are not imputed; build_windows skips any sample whose input window contains missing wind values.",
        }
    else:
        frame[used_wind_cols] = frame[used_wind_cols].interpolate(limit_direction="both").ffill().bfill()

    # aggregate 模式：把多台风机风速压缩为全场统计特征，降低缺失列影响。
    if mode == "aggregate":
        frame["wind_mean"] = frame[used_wind_cols].mean(axis=1)
        frame["wind_max"] = frame[used_wind_cols].max(axis=1)
        frame["wind_min"] = frame[used_wind_cols].min(axis=1)
        frame["wind_std"] = frame[used_wind_cols].std(axis=1).fillna(0.0)
        wind_features = ["wind_mean", "wind_max", "wind_min", "wind_std"]
    elif mode in {"raw", "raw_spatial_impute", "raw_drop_missing_windows"}:
        wind_features = [*used_wind_cols, *wind_missing_flag_columns]
    else:
        raise DataProcessingError(
            f"Unsupported data.feature_mode={mode}; use aggregate, raw, raw_spatial_impute, or raw_drop_missing_windows."
        )

    turbine_static_feature_columns: list[str] = []
    turbine_static_details: dict[str, Any] = {"enabled": False}
    if bool(data_cfg.get("use_turbine_static_features", False)):
        frame, turbine_static_feature_columns, turbine_static_details = add_turbine_static_features(
            frame,
            used_wind_cols,
            turbine_metadata,
        )

    feature_columns = ["actual_power_mw", *wind_features, *turbine_static_feature_columns]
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
        "wind_imputation_details": wind_imputation_details,
        "wind_missing_flag_columns": wind_missing_flag_columns,
        "use_turbine_static_features": bool(data_cfg.get("use_turbine_static_features", False)),
        "turbine_static_feature_columns": turbine_static_feature_columns,
        "turbine_static_feature_details": turbine_static_details,
        "turbine_static_metadata": dataframe_records(turbine_metadata) if turbine_metadata is not None and not turbine_metadata.empty else [],
        "turbine_static_metadata_conflicts": turbine_metadata_conflicts or [],
        "excluded_fields_policy": (
            "Forecast/theoretical/available power, wind direction, temperature, pressure, humidity, and NWP fields "
            "were excluded. Only measured historical power, historical wind speed, and fixed turbine metadata are used."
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
    turbine_metadata_frames = []
    for path, selection in zip(paths, audit["excel_files"]):
        frames.append(read_one_training_excel(path, selection))
        turbine_metadata_frames.append(read_turbine_metadata(path))
    merged = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    capacity_mw = detect_capacity(config, audit)
    turbine_metadata, turbine_metadata_conflicts = combine_turbine_metadata(turbine_metadata_frames)
    processed, feature_columns, metadata = prepare_features(
        merged,
        config,
        capacity_mw,
        turbine_metadata=turbine_metadata,
        turbine_metadata_conflicts=turbine_metadata_conflicts,
    )

    min_samples = int(config["data"].get("min_effective_samples", 1000))
    valid_columns = list(dict.fromkeys([*feature_columns, "actual_power_mw"]))
    valid_rows = processed[valid_columns].dropna().shape[0]
    if valid_rows < min_samples:
        raise DataProcessingError(
            f"Only {valid_rows} valid rows after processing; minimum required is {min_samples}. "
            "Check selected fields and missing-value policy."
        )

    processed_path = project_root() / "data" / "processed" / "training_frame.csv"
    processed.to_csv(processed_path, index=False, encoding="utf-8-sig")
    summary = []
    for col in list(dict.fromkeys(["actual_power_mw", *feature_columns])):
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
