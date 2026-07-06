from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_loss(history: list[dict], path: Path, title: str) -> None:
    if not history:
        return
    frame = pd.DataFrame(history)
    plt.figure(figsize=(8, 4))
    plt.plot(frame["epoch"], frame["train_loss"], label="train")
    plt.plot(frame["epoch"], frame["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_prediction_curve(predictions: pd.DataFrame, path: Path, title: str, max_points: int = 300) -> None:
    step1 = predictions[predictions["step"] == 1].head(max_points)
    if step1.empty:
        return
    plt.figure(figsize=(12, 4))
    plt.plot(step1["target_timestamp"], step1["actual_power_mw"], label="actual", linewidth=1.3)
    plt.plot(step1["target_timestamp"], step1["predicted_power_mw"], label="predicted", linewidth=1.2)
    plt.xlabel("Time")
    plt.ylabel("Power (MW)")
    plt.title(title)
    plt.legend()
    plt.xticks(rotation=25)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_error_curve(predictions: pd.DataFrame, path: Path, title: str, max_points: int = 300) -> None:
    step1 = predictions[predictions["step"] == 1].head(max_points)
    if step1.empty:
        return
    plt.figure(figsize=(12, 4))
    plt.plot(step1["target_timestamp"], step1["error_mw"], label="error", color="tab:red", linewidth=1.1)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Time")
    plt.ylabel("Error (MW)")
    plt.title(title)
    plt.xticks(rotation=25)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_model_comparison(metrics: pd.DataFrame, path: Path) -> None:
    overall = metrics[metrics["step"] == "overall"].copy()
    if overall.empty:
        return
    overall["label"] = overall["model"] + "_p" + overall["pred_len"].astype(str)
    plt.figure(figsize=(12, 5))
    plt.bar(overall["label"], overall["MAE"])
    plt.ylabel("MAE (MW)")
    plt.title("Model Comparison by Overall MAE")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
