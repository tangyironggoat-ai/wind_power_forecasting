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
- Feature mode: `raw_drop_missing_windows`
- Feature columns: `actual_power_mw, S01, S02, S03, S04, S05, S06, S07, S08, S09, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, S21, S22, S23, S24, S25, S26, S27, capacity_weighted_wind_mean, wind_longitude_weighted_mean, wind_latitude_weighted_mean, wind_elevation_weighted_mean, sample_turbine_wind_mean, hour_sin, hour_cos, dayofweek_sin, dayofweek_cos, month_sin, month_cos, dayofyear_sin, dayofyear_cos`
- Dropped wind columns: `none`
- Turbine static features: `['capacity_weighted_wind_mean', 'wind_longitude_weighted_mean', 'wind_latitude_weighted_mean', 'wind_elevation_weighted_mean', 'sample_turbine_wind_mean']`

## Cleaning

- Target missing rate before interpolation: 2.5899%
- Short target gaps were interpolated only within the configured limit.
- All raw Sxx wind-speed columns are retained, including S16 and S20.
- Wind-speed missing values are not imputed in this mode.
- Sliding windows containing missing wind speed values are skipped by `build_windows`, so missing periods do not participate in training, validation, or testing samples.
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

- Best overall MAE run: `persistence` pred_len=1 with MAE=2.2207 MW, RMSE=4.0334 MW, R2=0.9555.

| Model | pred_len | MAE | RMSE | MAPE | R2 | Samples |
|---|---:|---:|---:|---:|---:|---:|
| persistence | 1 | 2.2207 | 4.0334 | 23.8359 | 0.9555 | 11236 |
| gru | 1 | 2.8317 | 4.3511 | 37.7942 | 0.9483 | 11236 |
| lstm | 1 | 2.8486 | 4.5114 | 34.7848 | 0.9444 | 11236 |
| tcn | 1 | 3.1921 | 4.8402 | 40.7837 | 0.9360 | 11236 |
| persistence | 4 | 4.0837 | 7.4036 | 45.0779 | 0.8502 | 44920 |
| persistence | 16 | 8.1229 | 13.7019 | 92.7801 | 0.4859 | 179248 |
| tcn_gru_attention | 4 | 11.4316 | 15.5415 | 162.2547 | 0.3398 | 44920 |
| tcn_gru_attention | 1 | 12.4274 | 16.7106 | 176.3467 | 0.2367 | 11236 |
| tcn_gru_attention | 16 | 13.8270 | 18.3100 | 196.2982 | 0.0819 | 179248 |
- Full metrics are saved in `outputs_raw_drop_missing_windows/metrics.csv` and `outputs_raw_drop_missing_windows/metrics.json`.
- MAPE uses a safe filter: true power values with absolute value below metrics.mape_epsilon are excluded from MAPE denominator.
- In this run, the lightweight TCN-GRU-Attention model did not outperform Persistence for multi-step horizons; this is reported as-is and should guide later tuning.

## Prediction Curve Analysis

- Prediction and error curves are saved under `outputs_raw_drop_missing_windows/figures` for each trained run.
- Curves should be inspected together with MAE/RMSE because low-power periods can make percentage errors unstable.

## Limitations

- Current inputs are restricted to historical measured power and wind speed.
- Fixed turbine metadata such as capacity, longitude, latitude, and elevation can be used when enabled by config.
- NWP, wind direction, temperature, pressure, humidity, theoretical power, available power, and existing forecast power are not used.
- Long missing raw wind periods reduce the number of usable windows, but the corresponding turbine columns are not dropped.

## Deployment

- CLI prediction: `python src/predict.py --input_csv <recent.csv> --output_csv outputs/predictions/new_prediction.csv`
- API: `uvicorn src.api:app --host 0.0.0.0 --port 8000`
- Docker: `docker build -t wind-power-forecasting .` then run the image.

## Improvement Directions

- Add verified NWP features when available.
- Compare aggregate vs raw wind feature modes.
- Train longer or tune model capacity after reviewing validation curves.