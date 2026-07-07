"""训练主流程。

运行命令：
    python src/train.py --config configs/default.yaml

这个文件是项目的“总导演”：读取配置 -> 数据审计 -> 数据清洗 ->
构造滑动窗口 -> 训练/评估模型 -> 保存结果。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_audit import run_data_audit
from src.data_loader import load_and_prepare_data
from src.dataset import WindowDataset, build_windows, chronological_split
from src.evaluate import metrics_table, predictions_frame
from src.models import build_model
from src.models.persistence import persistence_predict
from src.preprocessing import fit_transform_windows, inverse_transform_target, save_scalers
from src.utils import ensure_dirs, load_config, save_json, select_device, set_seed, setup_logger
from src.visualization import plot_error_curve, plot_loss, plot_model_comparison, plot_prediction_curve


def should_run_model(model_name: str, pred_len: int, config: dict) -> bool:
    """判断某个模型是否需要在当前预测步长上运行。

    为了控制训练时间，LSTM/GRU/TCN 默认只做 pred_len=1；
    多步预测主要保留 Persistence 和 TCN-GRU-Attention。
    """
    if model_name not in config["models"]["run_models"]:
        return False
    if pred_len == 1:
        return True
    return model_name in config["models"].get("multi_step_models", [])


def metrics_from_existing_predictions(model_name: str, pred_len: int, config: dict, output_dir: Path) -> pd.DataFrame | None:
    """如果预测 CSV 已经存在，就直接从 CSV 重新计算指标。

    这样训练中断后可以续跑，不需要把已经训练完的模型再跑一遍。
    """
    path = output_dir / "predictions" / f"predictions_{model_name}_pred{pred_len}.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if frame.empty:
        return None
    actual = frame.pivot(index="sample_index", columns="step", values="actual_power_mw").sort_index(axis=1).to_numpy()
    pred = frame.pivot(index="sample_index", columns="step", values="predicted_power_mw").sort_index(axis=1).to_numpy()
    if actual.shape[1] != pred_len or pred.shape[1] != pred_len:
        return None
    return metrics_table(model_name, pred_len, actual, pred, epsilon=float(config["metrics"].get("mape_epsilon", 1.0)))


def make_loss(config: dict):
    """根据配置选择损失函数。默认 MSELoss。"""
    loss_name = str(config["training"].get("loss", "mse")).lower()
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name in {"smoothl1", "smooth_l1"}:
        return nn.SmoothL1Loss()
    raise ValueError(f"Unsupported training.loss={loss_name}")


def evaluate_model(model, loader, device, loss_fn):
    """在验证集或测试集上评估模型，返回损失、预测值、真实值。"""
    model.eval()
    losses = []
    predictions = []
    targets = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            losses.append(loss.item() * xb.size(0))
            predictions.append(pred.detach().cpu().numpy())
            targets.append(yb.detach().cpu().numpy())
    return sum(losses) / len(loader.dataset), np.concatenate(predictions), np.concatenate(targets)


def train_deep_model(
    model_name: str,
    pred_len: int,
    input_dim: int,
    train_xy,
    val_xy,
    test_xy,
    scaler_bundle,
    config: dict,
    output_dir: Path,
    model_dir: Path,
    target_timestamps: np.ndarray,
    logger,
):
    """训练一个深度学习模型。

    这里包含常见训练组件：
    - DataLoader：按 batch 送数据；
    - optimizer：更新模型参数；
    - scheduler：验证集不提升时降低学习率；
    - early stopping：验证集长期不提升就提前停止；
    - checkpoint：保存验证集最好的模型权重。
    """
    device = select_device(config)
    model = build_model(model_name, input_dim=input_dim, pred_len=pred_len, params=config.get("model_params", {})).to(device)
    loss_fn = make_loss(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(config["training"].get("scheduler_factor", 0.5)),
        patience=int(config["training"].get("scheduler_patience", 3)),
    )
    train_loader = DataLoader(
        WindowDataset(*train_xy),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(WindowDataset(*val_xy), batch_size=int(config["training"]["batch_size"]), shuffle=False)
    test_loader = DataLoader(WindowDataset(*test_xy), batch_size=int(config["training"]["batch_size"]), shuffle=False)

    best_loss = float("inf")
    best_state = None
    wait = 0
    history = []
    epochs = int(config["training"]["epochs"])
    min_delta = float(config["training"].get("min_delta", 0.0))
    patience = int(config["training"].get("early_stopping_patience", 10))
    clip = float(config["training"].get("gradient_clip", 0.0))
    started = time.time()

    for epoch in range(1, epochs + 1):
        # 训练阶段：允许模型更新参数。
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            if pred.shape != yb.shape:
                raise RuntimeError(f"{model_name} output shape {tuple(pred.shape)} != target shape {tuple(yb.shape)}")
            loss = loss_fn(pred, yb)
            loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            total += loss.item() * xb.size(0)
        train_loss = total / len(train_loader.dataset)
        # 验证阶段：不更新参数，只看泛化效果。
        val_loss, _, _ = evaluate_model(model, val_loader, device, loss_fn)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": float(train_loss), "val_loss": float(val_loss)})
        logger.info("%s pred_len=%s epoch=%03d train_loss=%.6f val_loss=%.6f", model_name, pred_len, epoch, train_loss, val_loss)

        # 只有验证集变好才保存最佳权重，避免保存过拟合后的模型。
        if val_loss < best_loss - min_delta:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                logger.info("%s pred_len=%s early stopping at epoch %d", model_name, pred_len, epoch)
                break

    if best_state is None:
        raise RuntimeError(f"{model_name} pred_len={pred_len} did not produce a best model state.")
    # 用验证集表现最好的权重做最终测试集评估。
    model.load_state_dict(best_state)
    test_loss, pred_scaled, y_scaled = evaluate_model(model, test_loader, device, loss_fn)
    pred = inverse_transform_target(pred_scaled, scaler_bundle)
    y_true = inverse_transform_target(y_scaled, scaler_bundle)

    checkpoint = {
        "model_name": model_name,
        "pred_len": pred_len,
        "input_dim": input_dim,
        "state_dict": best_state,
        "model_params": config.get("model_params", {}),
        "feature_columns": scaler_bundle.feature_columns,
        "target_column": scaler_bundle.target_column,
        "input_len": scaler_bundle.input_len,
        "test_loss_scaled": float(test_loss),
    }
    model_path = model_dir / f"best_{model_name}_pred{pred_len}.pt"
    torch.save(checkpoint, model_path)
    if pred_len == 1:
        shutil.copyfile(model_path, model_dir / f"best_{model_name}.pt")
    history_path = output_dir / "logs" / f"train_{model_name}_pred{pred_len}.log"
    pd.DataFrame(history).to_csv(output_dir / "logs" / f"loss_{model_name}_pred{pred_len}.csv", index=False)
    plot_loss(history, output_dir / "figures" / f"loss_curve_{model_name}_pred{pred_len}.png", f"{model_name} pred_len={pred_len}")

    predictions = predictions_frame(model_name, pred_len, target_timestamps, y_true, pred)
    predictions.to_csv(output_dir / "predictions" / f"predictions_{model_name}_pred{pred_len}.csv", index=False, encoding="utf-8-sig")
    plot_prediction_curve(
        predictions,
        output_dir / "figures" / f"prediction_curve_{model_name}_pred{pred_len}.png",
        f"{model_name} pred_len={pred_len}",
    )
    plot_error_curve(
        predictions,
        output_dir / "figures" / f"error_curve_{model_name}_pred{pred_len}.png",
        f"{model_name} pred_len={pred_len}",
    )
    metrics = metrics_table(model_name, pred_len, y_true, pred, epsilon=float(config["metrics"].get("mape_epsilon", 1.0)))
    return {
        "model": model_name,
        "pred_len": pred_len,
        "model_path": str(model_path),
        "history_path": str(history_path),
        "elapsed_seconds": float(time.time() - started),
        "metrics": metrics,
    }


def evaluate_persistence(pred_len, raw_test_x, raw_test_y, power_feature_index, target_timestamps, config, output_dir):
    """评估持续法基线。

    持续法假设未来功率等于输入窗口最后一个功率。
    它虽然简单，但在超短期预测里很强，是必须对比的工程基线。
    """
    pred = persistence_predict(raw_test_x, power_feature_index=power_feature_index, pred_len=pred_len)
    predictions = predictions_frame("persistence", pred_len, target_timestamps, raw_test_y, pred)
    predictions.to_csv(output_dir / "predictions" / f"predictions_persistence_pred{pred_len}.csv", index=False, encoding="utf-8-sig")
    plot_prediction_curve(
        predictions,
        output_dir / "figures" / f"prediction_curve_persistence_pred{pred_len}.png",
        f"persistence pred_len={pred_len}",
    )
    plot_error_curve(
        predictions,
        output_dir / "figures" / f"error_curve_persistence_pred{pred_len}.png",
        f"persistence pred_len={pred_len}",
    )
    return metrics_table("persistence", pred_len, raw_test_y, pred, epsilon=float(config["metrics"].get("mape_epsilon", 1.0)))


def write_final_report(output_dir: Path, audit: dict, data_meta: dict, metrics: pd.DataFrame, registry: dict, config: dict) -> None:
    """把数据、模型、指标和部署方式汇总成 final_report.md。"""
    overall = metrics[metrics["step"] == "overall"].sort_values("MAE")
    best = overall.iloc[0].to_dict() if not overall.empty else {}
    feature_mode = str(data_meta.get("feature_mode", "aggregate"))
    output_label = output_dir.as_posix()
    if feature_mode == "raw_drop_missing_windows":
        cleaning_notes = [
            "- All raw Sxx wind-speed columns are retained, including S16 and S20.",
            "- Wind-speed missing values are not imputed in this mode.",
            "- Sliding windows containing missing wind speed values are skipped by `build_windows`, so missing periods do not participate in training, validation, or testing samples.",
        ]
        missing_limit_note = "- Long missing raw wind periods reduce the number of usable windows, but the corresponding turbine columns are not dropped."
    elif feature_mode == "raw_spatial_impute":
        cleaning_notes = [
            "- All raw Sxx wind-speed columns are retained, including S16 and S20.",
            "- Missing wind-speed values are estimated from nearby turbines using longitude, latitude, and elevation distance, and missing-flag features are added.",
        ]
        missing_limit_note = "- Spatially imputed wind-speed values are estimates; compare this run with the no-imputation `raw_drop_missing_windows` strategy before choosing a final production setup."
    else:
        cleaning_notes = [
            "- Wind columns over the configured missing-rate threshold were excluded before feature construction.",
            "- Remaining wind-speed gaps were filled only after the column-selection step.",
        ]
        missing_limit_note = "- Long missing periods in some raw wind columns are excluded according to the configured threshold."
    lines = [
        "# Final Project Report",
        "",
        "## Data Overview",
        "",
        f"- Excel files used: {len(audit['excel_files'])}",
        f"- Time range: {data_meta['time_quality_before_reindex']['time_start']} to {data_meta['time_quality_before_reindex']['time_end']}",
        f"- Confirmed sampling interval: {data_meta['time_quality_before_reindex']['mode_interval']}",
        f"- Detected capacity MW: {data_meta.get('capacity_mw')}",
        "",
        "## Review Document",
        "",
        f"- Review PDF pages: {audit.get('pdf_summary', {}).get('pages') if audit.get('pdf_summary') else 'not available'}",
        "- The PDF is used as background for wind power forecasting task framing, model families, and metric choices.",
        "- No training samples or labels are extracted from the PDF.",
        "",
        "## Fields Used",
        "",
        f"- Target: `{data_meta['target_column']}`",
        f"- Feature mode: `{data_meta['feature_mode']}`",
        f"- Feature columns: `{', '.join(data_meta['feature_columns'])}`",
        f"- Dropped wind columns: `{', '.join(data_meta['dropped_wind_columns']) or 'none'}`",
        f"- Turbine static features: `{data_meta.get('turbine_static_feature_columns') or 'disabled'}`",
        "",
        "## Cleaning",
        "",
        f"- Target missing rate before interpolation: {data_meta['target_missing_rate_before_interpolation']:.4%}",
        "- Short target gaps were interpolated only within the configured limit.",
        *cleaning_notes,
        "- Negative power and out-of-range wind speed values were treated as invalid.",
        "",
        "## Task Definition",
        "",
        f"- Input length: {config['task']['input_len']} steps",
        f"- Prediction lengths: {config['task']['pred_lens']} steps",
        "- Splitting: chronological train/validation/test split; no random time split.",
        "",
        "## Model Structure",
        "",
        "- Persistence: repeats the latest observed historical power.",
        "- LSTM/GRU: recurrent sequence baselines.",
        "- TCN: causal temporal convolution baseline.",
        "- TCN-GRU-Attention: TCN local feature extraction, GRU temporal modeling, attention pooling, multi-step dense output.",
        "",
        "## Training Parameters",
        "",
        f"- Batch size: {config['training']['batch_size']}",
        f"- Epoch limit: {config['training']['epochs']}",
        f"- Learning rate: {config['training']['learning_rate']}",
        f"- Optimizer: {config['training']['optimizer']}",
        f"- Early stopping patience: {config['training']['early_stopping_patience']}",
        "",
        "## Results",
        "",
    ]
    if best:
        lines.append(
            f"- Best overall MAE run: `{best['model']}` pred_len={best['pred_len']} with MAE={best['MAE']:.4f} MW, "
            f"RMSE={best['RMSE']:.4f} MW, R2={best['R2']:.4f}."
        )
    lines.append("")
    lines.append("| Model | pred_len | MAE | RMSE | MAPE | R2 | Samples |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, row in overall.iterrows():
        lines.append(
            f"| {row['model']} | {int(row['pred_len'])} | {row['MAE']:.4f} | {row['RMSE']:.4f} | "
            f"{row['MAPE']:.4f} | {row['R2']:.4f} | {int(row['num_samples'])} |"
        )
    lines.extend(
        [
            f"- Full metrics are saved in `{output_label}/metrics.csv` and `{output_label}/metrics.json`.",
            "- MAPE uses a safe filter: true power values with absolute value below metrics.mape_epsilon are excluded from MAPE denominator.",
            "- In this run, the lightweight TCN-GRU-Attention model did not outperform Persistence for multi-step horizons; this is reported as-is and should guide later tuning.",
            "",
            "## Prediction Curve Analysis",
            "",
            f"- Prediction and error curves are saved under `{output_label}/figures` for each trained run.",
            "- Curves should be inspected together with MAE/RMSE because low-power periods can make percentage errors unstable.",
            "",
            "## Limitations",
            "",
            "- Current inputs are restricted to historical measured power and wind speed.",
            "- Fixed turbine metadata such as capacity, longitude, latitude, and elevation can be used when enabled by config.",
            "- NWP, wind direction, temperature, pressure, humidity, theoretical power, available power, and existing forecast power are not used.",
            missing_limit_note,
            "",
            "## Deployment",
            "",
            "- CLI prediction: `python src/predict.py --input_csv <recent.csv> --output_csv outputs/predictions/new_prediction.csv`",
            "- API: `uvicorn src.api:app --host 0.0.0.0 --port 8000`",
            "- Docker: `docker build -t wind-power-forecasting .` then run the image.",
            "",
            "## Improvement Directions",
            "",
            "- Add verified NWP features when available.",
            "- Compare aggregate vs raw wind feature modes.",
            "- Train longer or tune model capacity after reviewing validation curves.",
        ]
    )
    (output_dir / "final_report.md").write_text("\n".join(lines), encoding="utf-8-sig")


def main(config_path: str):
    """训练入口函数。"""
    config = load_config(config_path)
    set_seed(int(config["project"]["seed"]))
    output_dir, model_dir = ensure_dirs(config)
    logger = setup_logger("train", output_dir / "logs" / "train_all.log")
    logger.info("Starting project training with config=%s", config_path)
    logger.info("Using device=%s", select_device(config))

    # 第一步：审计真实 Excel，确认 sheet、时间列、功率列、风速列。
    audit = run_data_audit(config, output_dir)
    # 第二步：读取并清洗数据，得到模型可用的时间序列特征表。
    frame, feature_columns, data_meta = load_and_prepare_data(config, output_dir, audit=audit)
    save_json(data_meta, output_dir / "data_processing_metadata.json")
    with (output_dir / "config_snapshot.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)

    all_metrics = []
    registry = {"runs": []}
    scalers = {}
    input_len = int(config["task"]["input_len"])
    stride = int(config["task"].get("window_stride", 1))
    train_ratio = float(config["task"]["train_ratio"])
    val_ratio = float(config["task"]["val_ratio"])
    power_feature_index = feature_columns.index("actual_power_mw")

    for pred_len in config["task"]["pred_lens"]:
        pred_len = int(pred_len)
        # 第三步：针对每个预测长度构造滑动窗口样本。
        windows = build_windows(frame, feature_columns, "actual_power_mw", input_len, pred_len, stride=stride)
        train_w, val_w, test_w = chronological_split(windows, train_ratio, val_ratio)
        if len(test_w.x) == 0:
            raise RuntimeError(f"Test set is empty for pred_len={pred_len}.")

        # 第四步：只在训练集上 fit scaler，验证/测试只 transform。
        train_xy, val_xy, test_xy, scaler_bundle = fit_transform_windows(
            train_w.x,
            train_w.y,
            val_w.x,
            val_w.y,
            test_w.x,
            test_w.y,
            feature_columns,
            "actual_power_mw",
            input_len,
            pred_len,
        )
        scalers[pred_len] = scaler_bundle

        for model_name in config["models"]["run_models"]:
            if not should_run_model(model_name, pred_len, config):
                continue
            logger.info("Running model=%s pred_len=%s", model_name, pred_len)
            if bool(config["training"].get("skip_existing", False)):
                existing_metrics = metrics_from_existing_predictions(model_name, pred_len, config, output_dir)
                expected_model = model_dir / f"best_{model_name}_pred{pred_len}.pt"
                has_artifact = model_name == "persistence" or expected_model.exists()
                if existing_metrics is not None and has_artifact:
                    logger.info("Skipping existing completed run model=%s pred_len=%s", model_name, pred_len)
                    all_metrics.append(existing_metrics)
                    registry["runs"].append(
                        {
                            "model": model_name,
                            "pred_len": pred_len,
                            "model_path": None if model_name == "persistence" else str(expected_model),
                            "skipped_existing": True,
                        }
                    )
                    continue
            if model_name == "persistence":
                metrics = evaluate_persistence(
                    pred_len,
                    test_w.x,
                    test_w.y,
                    power_feature_index,
                    test_w.target_timestamps,
                    config,
                    output_dir,
                )
                all_metrics.append(metrics)
                registry["runs"].append({"model": model_name, "pred_len": pred_len, "model_path": None})
                continue
            result = train_deep_model(
                model_name,
                pred_len,
                input_dim=len(feature_columns),
                train_xy=train_xy,
                val_xy=val_xy,
                test_xy=test_xy,
                scaler_bundle=scaler_bundle,
                config=config,
                output_dir=output_dir,
                model_dir=model_dir,
                target_timestamps=test_w.target_timestamps,
                logger=logger,
            )
            all_metrics.append(result["metrics"])
            registry["runs"].append(
                {
                    "model": model_name,
                    "pred_len": pred_len,
                    "model_path": result["model_path"],
                    "elapsed_seconds": result["elapsed_seconds"],
                }
            )

    save_scalers(scalers, model_dir / "scaler.pkl")
    feature_config = {
        "feature_columns": feature_columns,
        "target_column": "actual_power_mw",
        "input_len": input_len,
        "pred_lens": config["task"]["pred_lens"],
        "data_metadata": data_meta,
    }
    save_json(feature_config, model_dir / "feature_config.json")
    metrics_frame = pd.concat(all_metrics, ignore_index=True)
    metrics_frame.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    save_json(metrics_frame.to_dict(orient="records"), output_dir / "metrics.json")
    plot_model_comparison(metrics_frame, output_dir / "figures" / "model_comparison.png")

    overall = metrics_frame[metrics_frame["step"] == "overall"].sort_values("MAE")
    if not overall.empty:
        best = overall.iloc[0]
        registry["best_overall"] = {"model": best["model"], "pred_len": int(best["pred_len"]), "MAE": float(best["MAE"])}
    save_json(registry, model_dir / "model_registry.json")
    joblib.dump({"registry": registry, "feature_config": feature_config}, model_dir / "deployment_metadata.pkl")
    write_final_report(output_dir, audit, data_meta, metrics_frame, registry, config)
    logger.info("Training finished. Outputs saved to %s", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
