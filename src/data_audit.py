"""数据审计模块。

这个文件的职责是：在训练之前先自动检查 Excel 文件结构。
这样做的原因是风电场 Excel 往往有多个 sheet，而且不同年份文件的表头可能不完全一致。
如果一上来就在代码里写死 sheet 名和列名，换一个文件就可能读错字段。
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import project_root, resolve_path, save_json


POWER_EXCLUDE = ("预报", "预测", "理论", "可用", "出清", "允许", "偏差", "电量", "AGC", "指令")
POWER_STRONG = ("实测功率", "实际全场有功功率", "实际功率", "有功功率", "actual_power")
WIND_EXCLUDE = ("预测", "预报", "理论", "功率")
TIME_HINTS = ("时间", "日期", "timestamp", "time", "date")


class DataAuditError(RuntimeError):
    pass


def stringify_columns(columns: pd.Index) -> list[str]:
    result = []
    for item in columns:
        if pd.isna(item):
            result.append("")
        else:
            result.append(str(item).strip())
    return result


def parse_datetime_ratio(series: pd.Series) -> float:
    sample = series.dropna().astype(str).head(300)
    if sample.empty:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(sample.str.replace(r"^T\s+", "", regex=True), errors="coerce")
    return float(parsed.notna().mean())


def find_time_column(df: pd.DataFrame) -> str | None:
    """自动寻找时间列。

    优先看列名里是否包含“时间/日期/time/date”；
    如果列名不明显，再尝试解析每一列的样本值，看哪一列最像 datetime。
    """
    columns = stringify_columns(df.columns)
    for col in columns:
        if any(hint.lower() in col.lower() for hint in TIME_HINTS):
            return col
    best_col = None
    best_ratio = 0.0
    for col in df.columns:
        ratio = parse_datetime_ratio(df[col])
        if ratio > best_ratio:
            best_col = str(col).strip()
            best_ratio = ratio
    return best_col if best_ratio >= 0.6 else None


def power_score(column_name: str) -> int:
    """给一个列名打分，判断它有多像“实测功率列”。

    注意：这里会排除“预报功率、理论功率、可用功率”等列。
    因为本项目目标是预测真实实测功率，不能把已有预报结果当输入或标签混用。
    """
    text = column_name.strip()
    lower = text.lower()
    if not text:
        return 0
    if any(ex in text for ex in POWER_EXCLUDE):
        return 0
    score = 0
    if any(key in text for key in POWER_STRONG) or "actual_power" in lower:
        score += 10
    if "功率" in text or "power" in lower:
        score += 2
    if "mw" in lower or "MW" in text:
        score += 1
    return score


def wind_score(column_name: str) -> int:
    """给一个列名打分，判断它有多像“风速列”。

    当前真实数据中，风机机舱风速列通常叫 S01/S02/...；
    测风塔或其他数据里也可能出现“风速（m/s）”这样的列。
    """
    text = column_name.strip()
    if not text:
        return 0
    if any(ex in text for ex in WIND_EXCLUDE):
        return 0
    if re.match(r"^S0?\d+", text, flags=re.IGNORECASE):
        return 8
    score = 0
    if "风速" in text or "wind_speed" in text.lower():
        score += 5
    if "m/s" in text.lower():
        score += 1
    return score


def numeric_stats(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series.astype("string").str.replace(",", "", regex=False), errors="coerce")
    if numeric.notna().sum() == 0:
        return {"numeric_count": 0, "min": None, "max": None, "mean": None}
    return {
        "numeric_count": int(numeric.notna().sum()),
        "min": float(numeric.min()),
        "max": float(numeric.max()),
        "mean": float(numeric.mean()),
    }


def read_candidate(path: Path, sheet: str, header_row: int, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet, header=header_row, nrows=nrows, engine="openpyxl")


def profile_candidate(path: Path, sheet: str, header_row: int) -> dict[str, Any]:
    """尝试用某一行作为表头读取 sheet，并统计该表头下识别出的字段。

    Excel 经常前一两行是标题或说明，所以不能默认第 1 行一定是表头。
    这里会尝试 header_row=0/1/2/3，最后选得分最高的方案。
    """
    try:
        df = read_candidate(path, sheet, header_row, nrows=1000)
    except Exception as exc:
        return {"header_row": header_row, "read_error": str(exc), "score": -1}

    df.columns = stringify_columns(df.columns)
    time_col = find_time_column(df)
    power_cols = [col for col in df.columns if power_score(col) > 0]
    wind_cols = [col for col in df.columns if wind_score(col) > 0]
    score = (8 if time_col else 0) + sum(power_score(col) for col in power_cols) + sum(wind_score(col) for col in wind_cols)
    if "风速" in sheet:
        score += 8
    if "功率" in sheet:
        score += 4
    return {
        "header_row": header_row,
        "columns": list(df.columns),
        "time_col": time_col,
        "power_cols": power_cols,
        "wind_cols": wind_cols,
        "score": int(score),
    }


def profile_sheet(path: Path, sheet: str, rows: int, cols: int) -> dict[str, Any]:
    candidates = [profile_candidate(path, sheet, header) for header in range(0, 4)]
    best = max(candidates, key=lambda item: item.get("score", -1))
    field_stats = []
    if best.get("score", -1) >= 0:
        try:
            df = read_candidate(path, sheet, int(best["header_row"]))
            df.columns = stringify_columns(df.columns)
            for col in df.columns:
                stat = {
                    "column": col,
                    "missing_count": int(df[col].isna().sum()),
                    "missing_rate": float(df[col].isna().mean()),
                    "dtype": str(df[col].dtype),
                }
                stat.update(numeric_stats(df[col]))
                field_stats.append(stat)
        except Exception:
            field_stats = []
    return {
        "sheet_name": sheet,
        "rows": int(rows),
        "cols": int(cols),
        "best_header_row": best.get("header_row"),
        "header": best.get("columns", []),
        "time_col": best.get("time_col"),
        "power_cols": best.get("power_cols", []),
        "wind_cols": best.get("wind_cols", []),
        "score": best.get("score", -1),
        "field_stats": field_stats,
        "header_candidates": candidates,
    }


def read_capacity_mw(path: Path) -> float | None:
    """从风电场信息 sheet 中读取装机容量。

    如果表头单位是“万千瓦”，会换算成 MW。
    例如 10 万千瓦 = 100 MW。
    """
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        for ws in wb.worksheets:
            rows = list(ws.iter_rows(min_row=1, max_row=min(ws.max_row, 5), values_only=True))
            if not rows:
                continue
            headers = [str(v).strip() if v is not None else "" for v in rows[0]]
            for index, header in enumerate(headers):
                if "装机容量" not in header:
                    continue
                for row in rows[1:]:
                    if index < len(row) and row[index] not in (None, ""):
                        value = pd.to_numeric(str(row[index]).strip(), errors="coerce")
                        if pd.notna(value):
                            capacity = float(value)
                            if "万千瓦" in header:
                                capacity *= 10.0
                            return capacity
    finally:
        wb.close()
    return None


def extract_pdf_summary(pdf_path: Path | None) -> dict[str, Any] | None:
    """提取综述 PDF 的基础信息。

    PDF 只用于项目背景和报告说明，不参与训练数据构造。
    """
    if pdf_path is None or not pdf_path.exists():
        return None
    reader = PdfReader(str(pdf_path))
    first_text = reader.pages[0].extract_text() or ""
    compact = " ".join(first_text.split())
    return {
        "path": str(pdf_path),
        "pages": len(reader.pages),
        "first_page_excerpt": compact[:1000],
    }


def audit_one_excel(path: Path) -> dict[str, Any]:
    """审计一个 Excel 文件，并选出最可信的功率 sheet 和风速 sheet。"""
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path}")
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet_dims = [(ws.title, ws.max_row or 0, ws.max_column or 0) for ws in wb.worksheets]
    finally:
        wb.close()

    sheets = [profile_sheet(path, name, rows, cols) for name, rows, cols in sheet_dims]
    power_candidates = []
    wind_candidates = []
    for sheet in sheets:
        if sheet["time_col"] and sheet["power_cols"]:
            best_power = max(sheet["power_cols"], key=power_score)
            power_candidates.append(
                {
                    "sheet_name": sheet["sheet_name"],
                    "header_row": sheet["best_header_row"],
                    "time_col": sheet["time_col"],
                    "target_col": best_power,
                    "score": power_score(best_power) + sheet["score"],
                }
            )
        if sheet["time_col"] and sheet["wind_cols"]:
            wind_candidates.append(
                {
                    "sheet_name": sheet["sheet_name"],
                    "header_row": sheet["best_header_row"],
                    "time_col": sheet["time_col"],
                    "wind_cols": sheet["wind_cols"],
                    "score": len(sheet["wind_cols"]) * 5 + sheet["score"],
                }
            )

    if not power_candidates:
        raise DataAuditError(f"No reliable measured power column found in {path}. Please set data.sheet_power and data.target_col.")
    if not wind_candidates:
        raise DataAuditError(f"No reliable wind speed columns found in {path}. Please set data.sheet_wind and data.wind_cols.")

    power_selected = max(power_candidates, key=lambda item: item["score"])
    wind_selected = max(wind_candidates, key=lambda item: item["score"])
    return {
        "excel_path": str(path),
        "file_name": path.name,
        "capacity_mw_detected": read_capacity_mw(path),
        "sheets": sheets,
        "selected_power": power_selected,
        "selected_wind": wind_selected,
    }


def excel_paths_from_config(config: dict[str, Any]) -> list[Path]:
    data = config["data"]
    paths = data.get("excel_paths") or [data.get("excel_path")]
    result = []
    for value in paths:
        if value:
            result.append(resolve_path(value, project_root()))
    if not result:
        raise FileNotFoundError("No Excel paths configured. Set data.excel_path or data.excel_paths.")
    return result


def write_audit_markdown(audit: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Data Audit Report",
        "",
        "This report is generated from the real Excel files before training.",
        "",
        "## Files",
        "",
    ]
    for item in audit["excel_files"]:
        lines.extend(
            [
                f"### {Path(item['excel_path']).name}",
                f"- Path: `{item['excel_path']}`",
                f"- Detected capacity MW: `{item['capacity_mw_detected']}`",
                f"- Selected power sheet: `{item['selected_power']['sheet_name']}`",
                f"- Selected target column: `{item['selected_power']['target_col']}`",
                f"- Selected wind sheet: `{item['selected_wind']['sheet_name']}`",
                f"- Selected wind columns: `{', '.join(item['selected_wind']['wind_cols'])}`",
                "",
                "| Sheet | Rows | Cols | Time Column | Power Columns | Wind Columns |",
                "|---|---:|---:|---|---|---|",
            ]
        )
        for sheet in item["sheets"]:
            lines.append(
                f"| {sheet['sheet_name']} | {sheet['rows']} | {sheet['cols']} | "
                f"{sheet.get('time_col') or ''} | {', '.join(sheet.get('power_cols') or [])} | "
                f"{', '.join(sheet.get('wind_cols') or [])} |"
            )
        lines.append("")

    if audit.get("pdf_summary"):
        pdf = audit["pdf_summary"]
        lines.extend(
            [
                "## Review PDF",
                "",
                f"- Path: `{pdf['path']}`",
                f"- Pages: `{pdf['pages']}`",
                "- Use: background only; no training data are extracted from the PDF.",
                "",
            ]
        )

    lines.extend(
        [
            "## Data Policy",
            "",
            "- Inputs are restricted to historical measured power and historical wind speed.",
            "- Forecast, theoretical, available power, wind direction, temperature, pressure, humidity, and NWP fields are excluded unless explicitly enabled in config.",
            "- Chronological train/validation/test split is required; no random time split is used.",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8-sig")


def run_data_audit(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """执行完整数据审计，并输出 Markdown/JSON 报告。"""
    excel_paths = excel_paths_from_config(config)
    pdf_path = config["data"].get("pdf_path")
    pdf_abs = resolve_path(pdf_path, project_root()) if pdf_path else None
    audit = {
        "excel_files": [audit_one_excel(path) for path in excel_paths],
        "pdf_summary": extract_pdf_summary(pdf_abs),
    }
    save_json(audit, output_dir / "data_audit_report.json")
    write_audit_markdown(audit, output_dir / "data_audit_report.md")
    return audit


if __name__ == "__main__":
    from src.utils import ensure_dirs, load_config

    cfg = load_config("configs/default.yaml")
    out, _ = ensure_dirs(cfg)
    run_data_audit(cfg, out)
