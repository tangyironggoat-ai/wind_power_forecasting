# Wind Power Forecasting

This project trains, evaluates, and deploys short-term and ultra-short-term wind power forecasting models from real wind farm Excel files.

The current implementation intentionally uses only:

- historical measured wind farm power
- historical wind speed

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
