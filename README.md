# Wind Power Forecasting

This project trains, evaluates, and deploys short-term and ultra-short-term wind power forecasting models from real wind farm Excel files.

The current implementation intentionally uses only:

- historical measured wind farm power
- historical wind speed
- fixed turbine metadata such as turbine capacity, longitude, latitude, elevation, and sample-turbine flag when enabled by config

It does not use NWP, wind direction, temperature, pressure, humidity, theoretical power, available power, or existing forecast power as model inputs.

## Data

Default training files are configured in `configs/default.yaml`:

- `../WindPower-Prediction-main/model/历史数据集/风场24年历史数据表（15分钟）.xlsx`
- `../WindPower-Prediction-main/model/历史数据集/风场25年历史数据表（15分钟）.xlsx`

The review PDF is used only for project background and README/report wording:

- `../WindPower-Prediction-main/model/风功率预测关键技术及其研究应用综述_王磊.pdf`

No training samples are extracted from the PDF.

## Project Structure

```text
wind_power_forecasting/
  configs/default.yaml
  src/
    data_audit.py
    data_loader.py
    preprocessing.py
    dataset.py
    models/
    train.py
    evaluate.py
    predict.py
    api.py
  tests/
  outputs/
  models/
```

## Train

From `wind_power_forecasting/`:

```powershell
python src/train.py --config configs/default.yaml
```

To run a raw wind-speed feature experiment without overwriting the aggregate baseline:

```powershell
python src/train.py --config configs/raw.yaml
```

`configs/raw.yaml` keeps each valid `Sxx` wind-speed column as an input feature and writes results to `outputs_raw/` and `models_raw/`. It also reads the `2、风机信息` sheet to derive spatial/static features such as capacity-weighted wind speed, wind-weighted longitude/latitude/elevation, and sample-turbine mean wind speed. This is useful when different turbines or measurement points have different longitude, latitude, elevation, or terrain exposure. Columns with excessive missing values are still excluded by `max_wind_missing_rate`.

To keep long-missing turbines such as `S16` and `S20`, run the spatial-imputation strategy:

```powershell
python src/train.py --config configs/raw_spatial_impute.yaml
```

`configs/raw_spatial_impute.yaml` writes results to `outputs_raw_spatial_impute/` and `models_raw_spatial_impute/`. It keeps all `Sxx` wind-speed columns, fills missing wind speeds from nearby turbines using turbine longitude/latitude/elevation, and adds `*_missing_flag` columns so the model can distinguish real measurements from imputed values.

To keep `S16`/`S20` but train only on complete real wind-speed windows:

```powershell
python src/train.py --config configs/raw_drop_missing_windows.yaml
```

`configs/raw_drop_missing_windows.yaml` writes results to `outputs_raw_drop_missing_windows/` and `models_raw_drop_missing_windows/`. It keeps all `Sxx` wind-speed columns, does not impute wind speed, and lets sliding-window construction skip any sample whose input window contains missing wind values. This is the cleanest option when future prediction inputs are expected to contain complete `S01`-`S27` measurements.

Training performs:

1. Excel sheet and field audit.
2. Automatic measured-power and wind-speed field identification.
3. 15-minute interval validation.
4. Chronological split.
5. Sliding-window sample construction.
6. Persistence, LSTM, GRU, TCN, and TCN-GRU-Attention training/evaluation according to config.
7. Metrics, predictions, figures, model weights, scalers, and reports export.

## Outputs

Key outputs:

- `outputs/data_audit_report.md`
- `outputs/data_audit_report.json`
- `outputs/processed_data_summary.csv`
- `outputs/metrics.csv`
- `outputs/metrics.json`
- `outputs/predictions/*.csv`
- `outputs/figures/*.png`
- `outputs/logs/*.log`
- `outputs/final_report.md`
- `models/*.pt`
- `models/scaler.pkl`
- `models/feature_config.json`
- `models/model_registry.json`

## Prediction CLI

The input CSV must contain the most recent `input_len` rows in chronological order. It must include `actual_power_mw` and either aggregate wind features (`wind_mean`, `wind_max`, `wind_min`, `wind_std`) or raw `Sxx` wind speed columns.

For a model trained with `configs/raw.yaml`, the prediction CSV/API records must include the exact raw wind columns saved in `models_raw/feature_config.json`, for example `S01`, `S02`, ... excluding any columns dropped during training. The static spatial features are regenerated automatically from the saved turbine metadata.

For a model trained with `configs/raw_spatial_impute.yaml`, the prediction CSV/API may include `S16` and `S20` when available. If they are missing in a prediction window, the same spatial-imputation rule is applied automatically and the corresponding missing flags are generated.

For a model trained with `configs/raw_drop_missing_windows.yaml`, prediction CSV/API records must provide complete raw wind columns required by `models_raw_drop_missing_windows/feature_config.json`. This strategy intentionally has no wind-speed imputation fallback.

```powershell
python src/predict.py --input_csv data/processed/recent_input.csv --output_csv outputs/predictions/new_prediction.csv
```

## API

```powershell
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`
- `POST /predict`

`/predict` receives JSON records for the recent `input_len` timesteps and returns future power predictions.

## Docker

```powershell
docker build -t wind-power-forecasting .
docker run -p 8000:8000 wind-power-forecasting
```

## Tests

```powershell
pytest tests
```

Tests cover sliding-window construction, metrics, model output shapes for `pred_len=1/4/16`, scaler fitting policy, and prediction checkpoint loading.

## Limitations

- The model depends on the quality of measured historical power and wind speed.
- Long missing periods in wind-speed columns are excluded according to `max_wind_missing_rate`.
- MAPE filters near-zero true power values using `metrics.mape_epsilon` to avoid division by zero and misleading percentage errors.
- Existing forecast columns in the Excel sheets are not used as inputs.
