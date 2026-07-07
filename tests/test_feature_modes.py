import pandas as pd

from src.data_loader import prepare_features
from src.dataset import build_windows


def base_config(feature_mode: str, use_turbine_static_features: bool = False) -> dict:
    return {
        "data": {
            "freq_minutes": 15,
            "feature_mode": feature_mode,
            "use_turbine_static_features": use_turbine_static_features,
            "use_time_features": True,
            "max_wind_missing_rate": 0.2,
            "max_target_missing_rate": 0.2,
            "target_interpolate_limit_steps": 2,
            "min_effective_samples": 1,
        }
    }


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=8, freq="15min"),
            "actual_power_mw": [1.0, 1.2, 1.4, 1.8, 2.0, 2.1, 2.2, 2.4],
            "S01": [3.0, 3.1, 3.2, 3.4, 3.5, 3.6, 3.7, 3.9],
            "S02": [4.0, 4.1, 4.2, 4.4, 4.5, 4.6, 4.7, 4.9],
            "source_file": "unit_test.xlsx",
        }
    )


def sample_turbine_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "turbine_id": ["S01", "S02", "S16", "S20"],
            "capacity_kw": [3600.0, 4000.0, 3600.0, 3600.0],
            "longitude": [113.60, 113.55, 113.57, 113.54],
            "latitude": [27.31, 27.29, 27.28, 27.28],
            "elevation_m": [1240.0, 1338.0, 1212.5, 1376.0],
            "is_sample_turbine": [False, True, False, False],
        }
    )


def test_raw_feature_mode_keeps_each_valid_wind_column():
    processed, feature_columns, metadata = prepare_features(sample_frame(), base_config("raw"), capacity_mw=None)

    assert metadata["feature_mode"] == "raw"
    assert "S01" in feature_columns
    assert "S02" in feature_columns
    assert "wind_mean" not in feature_columns
    assert processed[["S01", "S02"]].notna().all().all()


def test_aggregate_feature_mode_summarizes_valid_wind_columns():
    _, feature_columns, metadata = prepare_features(sample_frame(), base_config("aggregate"), capacity_mw=None)

    assert metadata["feature_mode"] == "aggregate"
    assert "wind_mean" in feature_columns
    assert "wind_std" in feature_columns
    assert "S01" not in feature_columns


def test_raw_feature_mode_can_add_turbine_static_spatial_features():
    processed, feature_columns, metadata = prepare_features(
        sample_frame(),
        base_config("raw", use_turbine_static_features=True),
        capacity_mw=None,
        turbine_metadata=sample_turbine_metadata(),
    )

    assert metadata["use_turbine_static_features"] is True
    assert "capacity_weighted_wind_mean" in feature_columns
    assert "wind_longitude_weighted_mean" in feature_columns
    assert "wind_elevation_weighted_mean" in feature_columns
    assert "sample_turbine_wind_mean" in feature_columns
    assert processed[metadata["turbine_static_feature_columns"]].notna().all().all()


def test_raw_spatial_impute_keeps_long_missing_wind_columns_with_flags():
    frame = sample_frame()
    frame["S16"] = [None, None, None, None, None, None, None, None]
    frame["S20"] = [5.0, None, 5.2, None, 5.5, None, 5.8, None]

    processed, feature_columns, metadata = prepare_features(
        frame,
        base_config("raw_spatial_impute", use_turbine_static_features=True),
        capacity_mw=None,
        turbine_metadata=sample_turbine_metadata(),
    )

    assert metadata["feature_mode"] == "raw_spatial_impute"
    assert metadata["dropped_wind_columns"] == []
    assert "S16" in feature_columns
    assert "S20" in feature_columns
    assert "S16_missing_flag" in feature_columns
    assert "S20_missing_flag" in feature_columns
    assert processed[["S16", "S20"]].notna().all().all()
    assert processed["S16_missing_flag"].sum() == len(processed)
    assert processed["S20_missing_flag"].sum() == 4


def test_raw_drop_missing_windows_keeps_missing_values_for_window_filtering():
    frame = sample_frame()
    frame["S16"] = [4.0, 4.1, None, 4.3, 4.4, 4.5, 4.6, 4.7]
    frame["S20"] = [5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7]

    processed, feature_columns, metadata = prepare_features(
        frame,
        base_config("raw_drop_missing_windows"),
        capacity_mw=None,
    )

    assert metadata["feature_mode"] == "raw_drop_missing_windows"
    assert metadata["dropped_wind_columns"] == []
    assert "S16" in feature_columns
    assert "S20" in feature_columns
    assert "S16_missing_flag" not in feature_columns
    assert processed["S16"].isna().sum() == 1

    windows = build_windows(processed, feature_columns, "actual_power_mw", input_len=2, pred_len=1)
    assert len(windows.x) == 4
