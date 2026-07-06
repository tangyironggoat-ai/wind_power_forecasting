"""FastAPI 在线推理接口。

启动命令：
    uvicorn src.api:app --host 0.0.0.0 --port 8000

接口：
    GET  /health  检查服务状态
    POST /predict 提交最近 input_len 个时间步，返回未来功率预测
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import PredictionInputError, predict_from_csv


app = FastAPI(title="Wind Power Forecasting API", version="1.0.0")


class PredictRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    records: list[dict[str, Any]] = Field(..., description="Recent input_len chronological rows with timestamp, actual_power_mw, and wind features.")
    model_path: str | None = None
    config_path: str = "configs/default.yaml"


@app.get("/health")
def health():
    """健康检查接口，用于部署平台确认服务是否活着。"""
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    """在线预测接口。

    为了复用 CLI 推理逻辑，这里会把 JSON records 临时转成 CSV，
    再调用 predict_from_csv 完成同一套预测流程。
    """
    if not request.records:
        raise HTTPException(status_code=400, detail="records is empty; provide recent input_len rows.")
    with tempfile.TemporaryDirectory() as tmpdir:
        input_csv = Path(tmpdir) / "input.csv"
        output_csv = Path(tmpdir) / "output.csv"
        pd.DataFrame(request.records).to_csv(input_csv, index=False, encoding="utf-8-sig")
        try:
            result = predict_from_csv(request.config_path, input_csv, output_csv, request.model_path)
        except (FileNotFoundError, PredictionInputError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"predictions": result.to_dict(orient="records")}
