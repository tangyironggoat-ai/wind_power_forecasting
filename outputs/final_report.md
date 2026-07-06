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
- Feature mode: `aggregate`
- Feature columns: `actual_power_mw, wind_mean, wind_max, wind_min, wind_std, hour_sin, hour_cos, dayofweek_sin, dayofweek_cos, month_sin, month_cos, dayofyear_sin, dayofyear_cos`
- Dropped wind columns: `S16, S20`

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

- Best overall MAE run: `lstm` pred_len=1 with MAE=2.1742 MW, RMSE=3.6170 MW, R2=0.9640.

| Model | pred_len | MAE | RMSE | MAPE | R2 | Samples |
|---|---:|---:|---:|---:|---:|---:|
| lstm | 1 | 2.1742 | 3.6170 | 20.1393 | 0.9640 | 13522 |
| gru | 1 | 2.2140 | 3.6072 | 21.3502 | 0.9642 | 13522 |
| persistence | 1 | 2.2581 | 3.9179 | 21.3422 | 0.9578 | 13522 |
| tcn | 1 | 2.3253 | 3.7653 | 22.6054 | 0.9610 | 13522 |
| persistence | 4 | 4.0943 | 7.1329 | 40.1058 | 0.8600 | 54060 |
| tcn_gru_attention | 1 | 6.9911 | 9.5310 | 90.5775 | 0.7500 | 13522 |
| persistence | 16 | 7.9503 | 13.0152 | 84.7980 | 0.5336 | 215824 |
| tcn_gru_attention | 4 | 8.0955 | 10.7633 | 104.6884 | 0.6812 | 54060 |
| tcn_gru_attention | 16 | 9.9006 | 14.1128 | 104.2032 | 0.4517 | 215824 |
- Full metrics are saved in `outputs/metrics.csv` and `outputs/metrics.json`.
- MAPE uses a safe filter: true power values with absolute value below metrics.mape_epsilon are excluded from MAPE denominator.
- In this run, the lightweight TCN-GRU-Attention model did not outperform Persistence for multi-step horizons; this is reported as-is and should guide later tuning.

## Prediction Curve Analysis

- Prediction and error curves are saved under `outputs/figures` for each trained run.
- Curves should be inspected together with MAE/RMSE because low-power periods can make percentage errors unstable.

## Limitations

- Current inputs are restricted to historical measured power and wind speed.
- NWP, wind direction, temperature, pressure, humidity, theoretical power, and existing forecast power are not used.
- Long missing periods in some raw wind columns are excluded according to the configured threshold.

## Deployment

- CLI prediction: `python src/predict.py --input_csv <recent.csv> --output_csv outputs/predictions/new_prediction.csv`
- API: `uvicorn src.api:app --host 0.0.0.0 --port 8000`
- Docker: `docker build -t wind-power-forecasting .` then run the image.

## Improvement Directions

- Add verified NWP features when available.
- Compare aggregate vs raw wind feature modes.
- Train longer or tune model capacity after reviewing validation curves.