from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
import matplotlib.pyplot as plt

ACTUAL_PATH = Path("data/answer/売上集計_20260101-20260131.csv")
PREDICTION_DIR = Path("data/prediction")
GRAPH_DIR = Path("data/graphs")
OUTPUT_ENCODING = "utf-8-sig"
DATE_COLUMN = "集計期間"
ACTUAL_COLUMN = "客数"
PREDICTION_COLUMN = "予測客数"


def parse_date(value: str) -> date:
    value = str(value).strip()
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"日付の形式が不正です: {value}")


def list_prediction_files(prediction_dir: Path) -> list[Path]:
    candidates = sorted(prediction_dir.glob("客数予測_*.csv"))
    if not candidates:
        raise FileNotFoundError(f"予測ファイルが見つかりません: {prediction_dir}")
    return candidates


def mean_absolute_percentage_error(actual: pd.Series, pred: pd.Series) -> float:
    denom = actual.replace(0, pd.NA)
    ratio = (actual - pred).abs() / denom
    return float(ratio.dropna().mean())


def symmetric_mape(actual: pd.Series, pred: pd.Series) -> float:
    denom = (actual.abs() + pred.abs())
    ratio = (actual - pred).abs() / denom.replace(0, pd.NA)
    return float(2 * ratio.dropna().mean())


def weighted_mape(actual: pd.Series, pred: pd.Series) -> float:
    denom = actual.abs().sum()
    if denom == 0:
        return 0.0
    return float((actual - pred).abs().sum() / denom)


def r2_score(actual: pd.Series, pred: pd.Series) -> float:
    ss_res = float(((actual - pred) ** 2).sum())
    mean_actual = float(actual.mean())
    ss_tot = float(((actual - mean_actual) ** 2).sum())
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def extract_model_name(path: Path) -> str:
    name = path.stem
    if name.startswith("客数予測_"):
        name = name.replace("客数予測_", "", 1)
    parts = name.split("_")
    if len(parts) >= 2:
        return parts[0]
    return "Model"


def metric_filename_key(model_name: str) -> str:
    if model_name.lower() == "xgboost":
        return "xgb"
    if model_name.lower() == "catboost":
        return "catboost"
    if model_name.lower() == "tft":
        return "tft"
    return model_name


def save_graphs(
    dates: Iterable[date],
    actual: pd.Series,
    pred: pd.Series,
    model_name: str,
) -> list[Path]:
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []

    timeseries_path = GRAPH_DIR / f"{model_name}_timeseries.png"
    plt.figure(figsize=(10, 5))
    plt.plot(dates, actual, marker="o", label="Actual")
    plt.plot(dates, pred, marker="x", label="Predicted")
    plt.title(f"{model_name} Prediction vs Actual")
    plt.xlabel("Date")
    plt.ylabel("Guest Count")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(timeseries_path)
    plt.close()
    output_paths.append(timeseries_path)

    scatter_path = GRAPH_DIR / f"{model_name}_scatter.png"
    plt.figure(figsize=(6, 6))
    plt.scatter(actual, pred, alpha=0.7)
    min_val = min(actual.min(), pred.min())
    max_val = max(actual.max(), pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="gray")
    plt.title(f"{model_name} Actual vs Predicted")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.tight_layout()
    plt.savefig(scatter_path)
    plt.close()
    output_paths.append(scatter_path)

    residual_path = GRAPH_DIR / f"{model_name}_residuals.png"
    residuals = actual - pred
    plt.figure(figsize=(10, 4))
    plt.plot(dates, residuals, marker="o")
    plt.axhline(0, color="gray", linestyle="--")
    plt.title(f"{model_name} Residuals")
    plt.xlabel("Date")
    plt.ylabel("Actual - Predicted")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(residual_path)
    plt.close()
    output_paths.append(residual_path)

    return output_paths


def main() -> None:
    actual_df = pd.read_csv(ACTUAL_PATH, encoding=OUTPUT_ENCODING)
    missing_actual = [col for col in (DATE_COLUMN, ACTUAL_COLUMN) if col not in actual_df.columns]
    if missing_actual:
        raise ValueError(f"正解データに必要な列がありません: {', '.join(missing_actual)}")
    prediction_paths = list_prediction_files(PREDICTION_DIR)
    actual_df = actual_df[[DATE_COLUMN, ACTUAL_COLUMN]].copy()
    actual_df[DATE_COLUMN] = actual_df[DATE_COLUMN].map(parse_date)

    for prediction_path in prediction_paths:
        pred_df = pd.read_csv(prediction_path, encoding=OUTPUT_ENCODING)
        if DATE_COLUMN not in pred_df.columns or PREDICTION_COLUMN not in pred_df.columns:
            raise ValueError(
                f"予測データに必要な列がありません: {prediction_path}"
            )

        pred_df = pred_df[[DATE_COLUMN, PREDICTION_COLUMN]].copy()
        pred_df[DATE_COLUMN] = pred_df[DATE_COLUMN].map(parse_date)

        merged = actual_df.merge(pred_df, on=DATE_COLUMN, how="inner")
        if merged.empty:
            raise ValueError("正解データと予測データの共通日付がありません。")

        actual = merged[ACTUAL_COLUMN].astype(float)
        pred = merged[PREDICTION_COLUMN].astype(float)

        mae = float((actual - pred).abs().mean())
        rmse = float(((actual - pred) ** 2).mean() ** 0.5)
        mse = float(((actual - pred) ** 2).mean())
        medae = float((actual - pred).abs().median())
        mape = mean_absolute_percentage_error(actual, pred)
        smape = symmetric_mape(actual, pred)
        wmape = weighted_mape(actual, pred)
        r2 = r2_score(actual, pred)

        model_name = extract_model_name(prediction_path)
        graph_paths = save_graphs(merged[DATE_COLUMN], actual, pred, model_name)
        metrics_key = metric_filename_key(model_name)
        metrics_path = PREDICTION_DIR / f"評価指標_{metrics_key}.csv"
        metrics_df = pd.DataFrame(
            [
                {"指標": "MAE", "値": mae},
                {"指標": "RMSE", "値": rmse},
                {"指標": "MAPE", "値": mape},
                {"指標": "sMAPE", "値": smape},
                {"指標": "R2", "値": r2},
                {"指標": "MSE", "値": mse},
                {"指標": "MedAE", "値": medae},
                {"指標": "WMAPE", "値": wmape},
            ]
        )
        metrics_df.to_csv(metrics_path, index=False, encoding=OUTPUT_ENCODING)

        print("評価対象ファイル")
        print(f"  正解: {ACTUAL_PATH}")
        print(f"  予測: {prediction_path}")
        print("評価結果")
        print(f"  MAE: {mae:.3f}")
        print(f"  RMSE: {rmse:.3f}")
        print(f"  MSE: {mse:.3f}")
        print(f"  MedAE: {medae:.3f}")
        print(f"  MAPE: {mape:.3%}")
        print(f"  sMAPE: {smape:.3%}")
        print(f"  WMAPE: {wmape:.3%}")
        print(f"  R2: {r2:.4f}")
        print(f"評価指標CSV: {metrics_path}")
        print("グラフ出力")
        for path in graph_paths:
            print(f"  {path}")
        print("評価指標の意味")
        print("  MAE: 絶対誤差の平均（小さいほど良い）")
        print("  RMSE: 二乗誤差の平方根（大きな誤差に敏感）")
        print("  MAPE: 実績に対する誤差率の平均（%）")
        print("  sMAPE: 実績と予測の平均に対する誤差率（%）")
        print("  R2: 決定係数（1に近いほど良い）")
        print("  MSE: 二乗誤差の平均")
        print("  MedAE: 絶対誤差の中央値（外れ値に強い）")
        print("  WMAPE: 実績の合計で重み付けした誤差率")
        print("評価名の意味")
        print("  timeseries: 日付ごとの実績と予測の推移を比較")
        print("  scatter: 実績と予測の一致度（45度線に近いほど良い）")
        print("  residuals: 予測誤差（実績 - 予測）の推移")


if __name__ == "__main__":
    main()
