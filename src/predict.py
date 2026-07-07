"""离线推理脚本。

运行示例：
    python src/predict.py --input_csv data/processed/recent_input.csv --output_csv outputs/predictions/new_prediction.csv

输入 CSV 需要提供最近 input_len 个时间步的数据。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import build_model
from src.preprocessing import load_scalers, inverse_transform_target
from src.data_loader import add_turbine_static_features, canonical_wind_name, impute_wind_missing_spatial
from src.utils import load_config, project_root, resolve_path, select_device


class PredictionInputError(RuntimeError):
    pass


def load_checkpoint(model_path: Path, device: torch.device) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    return torch.load(model_path, map_location=device, weights_only=False)


def build_prediction_result(config: dict, recent: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """把模型输出整理成统一的预测结果表。"""
    pred_len = len(pred)
    if "timestamp" in recent.columns and recent["timestamp"].notna().any():
        last_time = pd.to_datetime(recent["timestamp"].iloc[-1])
        future_times = pd.date_range(
            last_time + pd.Timedelta(minutes=int(config["data"]["freq_minutes"])),
            periods=pred_len,
            freq=f"{int(config['data']['freq_minutes'])}min",
        )
    else:
        future_times = [None] * pred_len

    return pd.DataFrame(
        {
            "step": np.arange(1, pred_len + 1),
            "target_timestamp": future_times,
            "predicted_power_mw": pred,
        }
    )


def save_prediction_result(result: pd.DataFrame, output_csv: str | Path, root: Path) -> pd.DataFrame:
    output_path = resolve_path(output_csv, root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    return result


def normalize_wind_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """把推理输入里的 S1/S01/S15★ 等风机列统一成训练时的 S01/S15 格式。"""
    rename_map = {}
    existing = set(frame.columns)
    for col in frame.columns:
        text = str(col).strip()
        if not text.upper().startswith("S"):
            continue
        canonical = canonical_wind_name(text)
        if canonical != text and canonical not in existing:
            rename_map[col] = canonical
    return frame.rename(columns=rename_map)


def prepare_recent_features(
    input_csv: Path,
    feature_columns: list[str],
    input_len: int,
    data_metadata: dict | None = None,
) -> pd.DataFrame:
    """准备最近 input_len 个时间步的输入特征。

    如果训练时使用 aggregate 风速特征，而输入 CSV 只有 S01/S02/...，
    这里会自动计算 wind_mean/wind_max/wind_min/wind_std。
    """
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    frame = pd.read_csv(input_csv, encoding="utf-8-sig")
    frame = normalize_wind_column_names(frame)
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame = frame.sort_values("timestamp")

    raw_wind_cols = [col for col in frame.columns if str(col).upper().startswith("S")]
    if {"wind_mean", "wind_max", "wind_min", "wind_std"}.issubset(feature_columns) and "wind_mean" not in frame.columns:
        if not raw_wind_cols:
            raise PredictionInputError(
                "Feature config expects aggregate wind features, but input CSV has neither wind_mean/wind_max/wind_min/wind_std "
                "nor raw Sxx wind columns."
            )
        wind = frame[raw_wind_cols].apply(pd.to_numeric, errors="coerce")
        frame["wind_mean"] = wind.mean(axis=1)
        frame["wind_max"] = wind.max(axis=1)
        frame["wind_min"] = wind.min(axis=1)
        frame["wind_std"] = wind.std(axis=1).fillna(0.0)

    if "actual_power_mw" not in frame.columns:
        candidates = [col for col in frame.columns if "功率" in str(col) or "power" in str(col).lower()]
        if candidates:
            frame["actual_power_mw"] = pd.to_numeric(frame[candidates[0]], errors="coerce")
        else:
            raise PredictionInputError("Input CSV must include actual_power_mw or a power column.")

    if "timestamp" in frame.columns:
        minute_of_day = frame["timestamp"].dt.hour * 60 + frame["timestamp"].dt.minute
        day_of_year = frame["timestamp"].dt.dayofyear
        frame["hour_sin"] = np.sin(2 * np.pi * minute_of_day / 1440.0)
        frame["hour_cos"] = np.cos(2 * np.pi * minute_of_day / 1440.0)
        frame["dayofweek_sin"] = np.sin(2 * np.pi * frame["timestamp"].dt.dayofweek / 7.0)
        frame["dayofweek_cos"] = np.cos(2 * np.pi * frame["timestamp"].dt.dayofweek / 7.0)
        frame["month_sin"] = np.sin(2 * np.pi * frame["timestamp"].dt.month / 12.0)
        frame["month_cos"] = np.cos(2 * np.pi * frame["timestamp"].dt.month / 12.0)
        frame["dayofyear_sin"] = np.sin(2 * np.pi * day_of_year / 366.0)
        frame["dayofyear_cos"] = np.cos(2 * np.pi * day_of_year / 366.0)

    data_metadata = data_metadata or {}
    # raw_spatial_impute 模型推理时，按训练保存的风机元数据复现插补值和 missing flag。
    expected_flag_cols = [col for col in data_metadata.get("wind_missing_flag_columns", []) if col in feature_columns]
    if expected_flag_cols and any(col not in frame.columns for col in expected_flag_cols):
        turbine_metadata = pd.DataFrame(data_metadata.get("turbine_static_metadata", []))
        used_wind_cols = data_metadata.get("used_wind_columns") or [
            col for col in feature_columns if str(col).upper().startswith("S") and not str(col).endswith("_missing_flag")
        ]
        k_neighbors = int(data_metadata.get("wind_imputation_details", {}).get("k_neighbors", 4))
        frame, _, _ = impute_wind_missing_spatial(frame, used_wind_cols, turbine_metadata, k_neighbors=k_neighbors)
        for flag_col in expected_flag_cols:
            if flag_col not in frame.columns:
                frame[flag_col] = 0.0

    # raw+静态空间特征模型推理时，按训练保存的风机元数据复现同一套派生特征。
    expected_static_cols = [
        col for col in data_metadata.get("turbine_static_feature_columns", []) if col in feature_columns
    ]
    if expected_static_cols and any(col not in frame.columns for col in expected_static_cols):
        turbine_metadata = pd.DataFrame(data_metadata.get("turbine_static_metadata", []))
        used_wind_cols = data_metadata.get("used_wind_columns") or [
            col for col in feature_columns if str(col).upper().startswith("S")
        ]
        frame, _, _ = add_turbine_static_features(frame, used_wind_cols, turbine_metadata)

    missing = [col for col in feature_columns if col not in frame.columns]
    if missing:
        raise PredictionInputError(f"Input CSV is missing required feature columns: {missing}")
    if len(frame) < input_len:
        raise PredictionInputError(f"API/CLI input length is insufficient: need {input_len}, got {len(frame)}.")
    recent = frame.tail(input_len).copy()
    for col in feature_columns:
        recent[col] = pd.to_numeric(recent[col], errors="coerce")
    if recent[feature_columns].isna().any().any():
        bad_cols = recent[feature_columns].columns[recent[feature_columns].isna().any()].tolist()
        raise PredictionInputError(f"Input contains missing/non-numeric values in required columns: {bad_cols}")
    return recent


def predict_from_csv(config_path: str | Path, input_csv: str | Path, output_csv: str | Path, model_path: str | Path | None = None):
    """从 CSV 加载最近历史数据，并输出未来功率预测。"""
    config = load_config(config_path)
    root = project_root()
    model_dir = resolve_path(config["output"]["model_dir"], root)
    device = select_device(config)
    feature_config = {}
    feature_config_path = model_dir / "feature_config.json"
    if feature_config_path.exists():
        with feature_config_path.open("r", encoding="utf-8") as handle:
            feature_config = json.load(handle)
    data_metadata = feature_config.get("data_metadata", {})

    if model_path is None:
        registry_path = model_dir / "model_registry.json"
        if not registry_path.exists():
            raise FileNotFoundError("model_registry.json not found. Train models before prediction.")
        with registry_path.open("r", encoding="utf-8") as handle:
            registry = json.load(handle)
        best = registry.get("best_overall")
        if not best:
            raise FileNotFoundError("No best_overall entry in model_registry.json.")
        if str(best["model"]).lower() == "persistence":
            pred_len = int(best["pred_len"])
            input_len = int(feature_config.get("input_len", config.get("task", {}).get("input_len", 1)))
            recent = prepare_recent_features(resolve_path(input_csv, root), ["actual_power_mw"], input_len)
            pred = np.repeat(float(recent["actual_power_mw"].iloc[-1]), pred_len)
            return save_prediction_result(build_prediction_result(config, recent, pred), output_csv, root)
        model_path = model_dir / f"best_{best['model']}_pred{int(best['pred_len'])}.pt"
    else:
        model_path = resolve_path(model_path, root)

    checkpoint = load_checkpoint(model_path, device)
    pred_len = int(checkpoint["pred_len"])
    input_len = int(checkpoint["input_len"])
    feature_columns = checkpoint["feature_columns"]
    scalers = load_scalers(model_dir / "scaler.pkl")
    if pred_len not in scalers:
        raise FileNotFoundError(f"No scaler found for pred_len={pred_len}.")
    scaler = scalers[pred_len]

    recent = prepare_recent_features(resolve_path(input_csv, root), feature_columns, input_len, data_metadata=data_metadata)
    x = recent[feature_columns].to_numpy(dtype="float32")[None, :, :]
    # 使用训练时保存的 feature_scaler，不重新 fit，保证推理和训练口径一致。
    x_scaled = scaler.feature_scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape).astype("float32")

    model = build_model(checkpoint["model_name"], input_dim=checkpoint["input_dim"], pred_len=pred_len, params=checkpoint["model_params"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.tensor(x_scaled, dtype=torch.float32, device=device)).cpu().numpy()
    # 模型输出是标准化后的功率，需要反归一化回 MW。
    pred = inverse_transform_target(pred_scaled, scaler)[0]

    return save_prediction_result(build_prediction_result(config, recent, pred), output_csv, root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--model_path", default=None)
    args = parser.parse_args()
    result = predict_from_csv(args.config, args.input_csv, args.output_csv, args.model_path)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
