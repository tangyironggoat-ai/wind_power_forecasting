# Final Project Report

## Data Overview

- Excel files used: 2
- Time range: 2024-01-01 00:00:00 to 2025-12-30 23:45:00
- Confirmed sampling interval: 0 days 00:15:00
- Detected capacity MW: 100.0

## Review Document

- Review PDF pages: 15
- The PDF is used as background for wind power forecasting task framing, model families, and metric choices.
- No training samples or labels are extracted from the PDF.

## Fields Used

- Target: `actual_power_mw`
- Feature mode: `raw`
- Feature columns: `actual_power_mw, S01, S02, S03, S04, S05, S06, S07, S08, S09, S10, S11, S12, S13, S14, S15, S17, S18, S19, S21, S22, S23, S24, S25, S26, S27, capacity_weighted_wind_mean, wind_longitude_weighted_mean, wind_latitude_weighted_mean, wind_elevation_weighted_mean, sample_turbine_wind_mean, hour_sin, hour_cos, dayofweek_sin, dayofweek_cos, month_sin, month_cos, dayofyear_sin, dayofyear_cos`
- Dropped wind columns: `S16, S20`
- Turbine static features: `['capacity_weighted_wind_mean', 'wind_longitude_weighted_mean', 'wind_latitude_weighted_mean', 'wind_elevation_weighted_mean', 'sample_turbine_wind_mean']`

## Cleaning

- Target missing rate before interpolation: 2.5899%
- Short target gaps were interpolated only within the configured limit.
- Wind columns over the configured missing-rate threshold were excluded before feature construction.
- Negative power and out-of-range wind speed values were treated as invalid.

## Task Definition

- Input length: 96 steps
- Prediction lengths: [1, 4, 16] steps
- Splitting: chronological train/validation/test split; no random time split.

## Model Structure

- Persistence: repeats the latest observed historical power.
- LSTM/GRU: recurrent sequence baselines.
- TCN: causal temporal convolution baseline.
- TCN-GRU-Attention: TCN local feature extraction, GRU temporal modeling, attention pooling, multi-step dense output.

## Training Parameters

- Batch size: 1024
- Epoch limit: 8
- Learning rate: 0.001
- Optimizer: adamw
- Early stopping patience: 3

## Results

- Best overall MAE run: `persistence` pred_len=1 with MAE=2.2581 MW, RMSE=3.9179 MW, R2=0.9578.

| Model | pred_len | MAE | RMSE | MAPE | R2 | Samples |
|---|---:|---:|---:|---:|---:|---:|
| persistence | 1 | 2.2581 | 3.9179 | 21.3422 | 0.9578 | 13522 |
| lstm | 1 | 2.7613 | 4.3324 | 26.0134 | 0.9483 | 13522 |
| gru | 1 | 2.8019 | 4.2086 | 29.8028 | 0.9513 | 13522 |
| tcn | 1 | 3.1808 | 4.6742 | 32.9577 | 0.9399 | 13522 |
| persistence | 4 | 4.0943 | 7.1329 | 40.1058 | 0.8600 | 54060 |
| tcn_gru_attention | 1 | 7.0461 | 10.0039 | 83.0400 | 0.7246 | 13522 |
| persistence | 16 | 7.9503 | 13.0152 | 84.7980 | 0.5336 | 215824 |
| tcn_gru_attention | 4 | 8.1694 | 11.3305 | 96.2659 | 0.6467 | 54060 |
| tcn_gru_attention | 16 | 13.6620 | 17.5719 | 174.6542 | 0.1499 | 215824 |
- Full metrics are saved in `outputs/metrics.csv` and `outputs/metrics.json`.
- MAPE uses a safe filter: true power values with absolute value below metrics.mape_epsilon are excluded from MAPE denominator.
- In this run, the lightweight TCN-GRU-Attention model did not outperform Persistence for multi-step horizons; this is reported as-is and should guide later tuning.

## Prediction Curve Analysis

- Prediction and error curves are saved under `outputs/figures` for each trained run.
- Curves should be inspected together with MAE/RMSE because low-power periods can make percentage errors unstable.

## Limitations

- Current inputs are restricted to historical measured power and wind speed.
- Fixed turbine metadata such as capacity, longitude, latitude, and elevation can be used when enabled by config.
- NWP, wind direction, temperature, pressure, humidity, theoretical power, available power, and existing forecast power are not used.
- Long missing periods in some raw wind columns are excluded according to the configured threshold.

## Deployment

- CLI prediction: `python src/predict.py --input_csv <recent.csv> --output_csv outputs/predictions/new_prediction.csv`
- API: `uvicorn src.api:app --host 0.0.0.0 --port 8000`
- Docker: `docker build -t wind-power-forecasting .` then run the image.

## Improvement Directions

- Add verified NWP features when available.
- Compare aggregate vs raw wind feature modes.
- Train longer or tune model capacity after reviewing validation curves.