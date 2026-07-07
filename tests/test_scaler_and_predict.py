from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.gru import GRUForecaster
from src.preprocessing import fit_transform_windows, save_scalers
from src.predict import prepare_recent_features, predict_from_csv
from src.utils import save_json


def test_scaler_fit_uses_train_only():
    x_train = np.ones((4, 3, 2), dtype="float32")
    y_train = np.ones((4, 1), dtype="float32")
    x_val = np.ones((2, 3, 2), dtype="float32") * 100
    y_val = np.ones((2, 1), dtype="float32") * 100
    x_test = x_val.copy()
    y_test = y_val.copy()
    _, _, _, bundle = fit_transform_windows(x_train, y_train, x_val, y_val, x_test, y_test, ["a", "b"], "target", 3, 1)
    assert np.allclose(bundle.feature_scaler.mean_, [1.0, 1.0])
    assert np.allclose(bundle.target_scaler.mean_, [1.0])


def test_predict_cli_core_loads_checkpoint(tmp_path: Path, monkeypatch):
    project = tmp_path
    (project / "configs").mkdir()
    (project / "models").mkdir()
    (project / "outputs").mkdir()
    config_path = project / "configs" / "default.yaml"
    config_path.write_text(
        """
project:
  name: test
  seed: 42
  device: cpu
data:
  freq_minutes: 15
output:
  model_dir: models
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("src.predict.project_root", lambda: project)
    model = GRUForecaster(input_dim=2, pred_len=1, hidden_size=4)
    checkpoint = {
        "model_name": "gru",
        "pred_len": 1,
        "input_dim": 2,
        "state_dict": model.state_dict(),
        "model_params": {"gru": {"hidden_size": 4, "num_layers": 1, "dropout": 0.0}},
        "feature_columns": ["actual_power_mw", "wind_mean"],
        "target_column": "actual_power_mw",
        "input_len": 3,
    }
    torch.save(checkpoint, project / "models" / "best_gru_pred1.pt")
    x = np.arange(12, dtype="float32").reshape(6, 1, 2)
    y = np.arange(6, dtype="float32").reshape(6, 1)
    _, _, _, bundle = fit_transform_windows(x[:4], y[:4], x[4:5], y[4:5], x[5:], y[5:], ["actual_power_mw", "wind_mean"], "actual_power_mw", 1, 1)
    save_scalers({1: bundle}, project / "models" / "scaler.pkl")
    save_json({"best_overall": {"model": "gru", "pred_len": 1}}, project / "models" / "model_registry.json")
    input_csv = project / "input.csv"
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="15min"),
            "actual_power_mw": [1.0, 2.0, 3.0],
            "wind_mean": [4.0, 5.0, 6.0],
        }
    ).to_csv(input_csv, index=False)
    result = predict_from_csv(config_path, input_csv, project / "out.csv", project / "models" / "best_gru_pred1.pt")
    assert len(result) == 1
    assert (project / "out.csv").exists()


def test_predict_cli_supports_persistence_best_without_checkpoint(tmp_path: Path, monkeypatch):
    project = tmp_path
    (project / "configs").mkdir()
    (project / "models").mkdir()
    config_path = project / "configs" / "default.yaml"
    config_path.write_text(
        """
project:
  name: test
  seed: 42
  device: cpu
data:
  freq_minutes: 15
task:
  input_len: 3
output:
  model_dir: models
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("src.predict.project_root", lambda: project)
    save_json({"best_overall": {"model": "persistence", "pred_len": 4}}, project / "models" / "model_registry.json")
    save_json({"input_len": 3, "data_metadata": {}}, project / "models" / "feature_config.json")
    input_csv = project / "input.csv"
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="15min"),
            "actual_power_mw": [1.0, 2.0, 3.5],
        }
    ).to_csv(input_csv, index=False)

    result = predict_from_csv(config_path, input_csv, project / "out.csv")

    assert result["predicted_power_mw"].tolist() == [3.5, 3.5, 3.5, 3.5]
    assert (project / "out.csv").exists()


def test_prepare_recent_features_creates_zero_missing_flags_when_current_wind_is_present(tmp_path: Path):
    input_csv = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="15min"),
            "actual_power_mw": [1.0, 2.0, 3.0],
            "S01": [4.0, 4.1, 4.2],
            "S16": [5.0, 5.1, 5.2],
        }
    ).to_csv(input_csv, index=False)
    data_metadata = {
        "used_wind_columns": ["S01", "S16"],
        "wind_missing_flag_columns": ["S16_missing_flag"],
        "wind_imputation_details": {"k_neighbors": 1},
        "turbine_static_metadata": [
            {"turbine_id": "S01", "longitude": 113.60, "latitude": 27.31, "elevation_m": 1240.0},
            {"turbine_id": "S16", "longitude": 113.57, "latitude": 27.28, "elevation_m": 1212.5},
        ],
    }

    recent = prepare_recent_features(
        input_csv,
        ["actual_power_mw", "S01", "S16", "S16_missing_flag"],
        input_len=3,
        data_metadata=data_metadata,
    )

    assert recent["S16_missing_flag"].tolist() == [0.0, 0.0, 0.0]
