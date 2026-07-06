# Data Audit Report

This report is generated from the real Excel files before training.

## Files

### 风场24年历史数据表（15分钟）.xlsx
- Path: `F:\Wind Power Prediction\WindPower-Prediction-main\model\历史数据集\风场24年历史数据表（15分钟）.xlsx`
- Detected capacity MW: `100.0`
- Selected power sheet: `6、超短期预报功率`
- Selected target column: `实测功率（MW）`
- Selected wind sheet: `3、历史机舱风速`
- Selected wind columns: `S01, S02, S03, S04, S05, S06, S07, S08, S09, S10, S11, S12, S13, S14, S15★, S16, S17, S18★, S19, S20, S21, S22, S23, S24, S25, S26, S27`

| Sheet | Rows | Cols | Time Column | Power Columns | Wind Columns |
|---|---:|---:|---|---|---|
| 1、风电场信息 | 14 | 10 |  |  |  |
| 2、风机信息 | 28 | 14 | 并网时间 |  | 额定风速（m/s）, 切入风速（m/s）, 切出风速（m/s） |
| 3、历史机舱风速 | 35138 | 28 | 时间 |  | S01, S02, S03, S04, S05, S06, S07, S08, S09, S10, S11, S12, S13, S14, S15★, S16, S17, S18★, S19, S20, S21, S22, S23, S24, S25, S26, S27 |
| 4、测风塔信息 | 2 | 13 | 海拔（米） |  |  |
| 5、气象预测风速 | 2 | 2 | 时间 |  | 风速（m/s） |
| 6、超短期预报功率 | 35137 | 12 | 时间 | 超短期（MW）, 实测功率（MW） |  |
| 7、短期预报功率 | 35137 | 2 | 时间 |  |  |
| 8、历史理论功率 | 35137 | 4 | 时间（每15分钟） |  |  |
| 9、历史可用功率 | 35137 | 3 | 时间（每15分钟） |  |  |

### 风场25年历史数据表（15分钟）.xlsx
- Path: `F:\Wind Power Prediction\WindPower-Prediction-main\model\历史数据集\风场25年历史数据表（15分钟）.xlsx`
- Detected capacity MW: `100.0`
- Selected power sheet: `6、超短期预报功率`
- Selected target column: `实测功率（MW）`
- Selected wind sheet: `3、历史机舱风速`
- Selected wind columns: `S01, S02, S03, S04, S05, S06, S07, S08, S09, S10, S11, S12, S13, S14, S15★, S16, S17, S18★, S19, S20, S21, S22, S23, S24, S25, S26, S27`

| Sheet | Rows | Cols | Time Column | Power Columns | Wind Columns |
|---|---:|---:|---|---|---|
| 1、风电场信息 | 14 | 10 |  |  |  |
| 2、风机信息 | 28 | 14 | 并网时间 |  | 额定风速（m/s）, 切入风速（m/s）, 切出风速（m/s） |
| 3、历史机舱风速 | 34946 | 28 | 时间 |  | S01, S02, S03, S04, S05, S06, S07, S08, S09, S10, S11, S12, S13, S14, S15★, S16, S17, S18★, S19, S20, S21, S22, S23, S24, S25, S26, S27 |
| 4、测风塔信息 | 2 | 13 | 海拔（米） |  |  |
| 5、气象预测风速 | 2 | 2 | 时间 |  | 风速（m/s） |
| 6、超短期预报功率 | 34945 | 14 | 时间 | 超短期15min（MW）, 超短期60min（MW）, 超短期240min（MW）, 实测功率（MW） |  |
| 7、短期预报功率 | 34945 | 2 | 时间 |  |  |
| 8、历史理论功率 | 34945 | 4 | 时间（每15分钟） |  |  |
| 9、历史可用功率 | 34945 | 3 | 时间（每15分钟） |  |  |

## Review PDF

- Path: `F:\Wind Power Prediction\WindPower-Prediction-main\model\风功率预测关键技术及其研究应用综述_王磊.pdf`
- Pages: `15`
- Use: background only; no training data are extracted from the PDF.

## Data Policy

- Inputs are restricted to historical measured power and historical wind speed.
- Forecast, theoretical, available power, wind direction, temperature, pressure, humidity, and NWP fields are excluded unless explicitly enabled in config.
- Chronological train/validation/test split is required; no random time split is used.