from __future__ import annotations

from pathlib import Path

import pandas as pd

PREDICTION_DIR = Path("data/prediction")
OUTPUT_PATH = PREDICTION_DIR / "比較表_総合スコア.csv"
OUTPUT_ENCODING = "utf-8-sig"

METRICS = ["MAE", "RMSE", "MAPE", "sMAPE", "R2", "MSE", "MedAE", "WMAPE"]


def load_metrics(prediction_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(prediction_dir.glob("評価指標_*.csv")):
        df = pd.read_csv(path, encoding=OUTPUT_ENCODING)
        metric_map = {row["指標"]: row["値"] for _, row in df.iterrows()}
        model_name = path.stem.replace("評価指標_", "", 1)
        row = {"モデル": model_name}
        for metric in METRICS:
            row[metric] = float(metric_map.get(metric, 0.0))
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"評価指標ファイルが見つかりません: {prediction_dir}")
    return pd.DataFrame(rows)


def normalize_scores(df: pd.DataFrame) -> pd.DataFrame:
    scores = df.copy()
    for metric in METRICS:
        values = scores[metric]
        min_val = values.min()
        max_val = values.max()
        if max_val == min_val:
            scores[metric] = 0.0
            continue
        if metric == "R2":
            scores[metric] = (max_val - values) / (max_val - min_val)
        else:
            scores[metric] = (values - min_val) / (max_val - min_val)
    return scores


def main() -> None:
    raw = load_metrics(PREDICTION_DIR)
    normalized = normalize_scores(raw)
    normalized["総合スコア"] = normalized[METRICS].mean(axis=1)
    normalized = normalized.sort_values("総合スコア").reset_index(drop=True)
    normalized["順位"] = normalized.index + 1

    output = raw.merge(
        normalized[["モデル", "総合スコア", "順位"]], on="モデル", how="left"
    )
    output = output.sort_values("総合スコア").reset_index(drop=True)
    output.to_csv(OUTPUT_PATH, index=False, encoding=OUTPUT_ENCODING)

    print(f"比較表を出力しました: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
