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
- Feature mode: `raw_spatial_impute`
- Feature columns: `actual_power_mw, S01, S02, S03, S04, S05, S06, S07, S08, S09, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, S21, S22, S23, S24, S25, S26, S27, S01_missing_flag, S02_missing_flag, S03_missing_flag, S04_missing_flag, S05_missing_flag, S06_missing_flag, S07_missing_flag, S08_missing_flag, S09_missing_flag, S10_missing_flag, S11_missing_flag, S12_missing_flag, S13_missing_flag, S14_missing_flag, S15_missing_flag, S16_missing_flag, S17_missing_flag, S18_missing_flag, S19_missing_flag, S20_missing_flag, S21_missing_flag, S22_missing_flag, S23_missing_flag, S24_missing_flag, S25_missing_flag, S26_missing_flag, S27_missing_flag, capacity_weighted_wind_mean, wind_longitude_weighted_mean, wind_latitude_weighted_mean, wind_elevation_weighted_mean, sample_turbine_wind_mean, hour_sin, hour_cos, dayofweek_sin, dayofweek_cos, month_sin, month_cos, dayofyear_sin, dayofyear_cos`
- Dropped wind columns: `none`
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
| tcn | 1 | 3.0345 | 4.5253 | 31.7379 | 0.9436 | 13522 |
| lstm | 1 | 3.0655 | 4.5127 | 34.6198 | 0.9440 | 13522 |
| gru | 1 | 3.5696 | 5.2316 | 41.6692 | 0.9247 | 13522 |
| persistence | 4 | 4.0943 | 7.1329 | 40.1058 | 0.8600 | 54060 |
| persistence | 16 | 7.9503 | 13.0152 | 84.7980 | 0.5336 | 215824 |
| tcn_gru_attention | 1 | 8.1443 | 11.4529 | 85.6523 | 0.6390 | 13522 |
| tcn_gru_attention | 4 | 12.4275 | 16.7565 | 142.5644 | 0.2274 | 54060 |
| tcn_gru_attention | 16 | 14.1688 | 17.8107 | 188.6840 | 0.1267 | 215824 |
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