from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

INPUT_PATH = Path("data/combined/売上集計_2025年度_集計売上.csv")
MODEL_PATH = Path("data/model/guest_count_xgb.json")
OUTPUT_ENCODING = "utf-8-sig"
TARGET_COLUMN = "客数"
DATE_COLUMN = "集計期間"

FEATURE_COLUMNS = [
    "曜日",
    "週末フラグ",
    "月",
    "日",
    "年",
    "週番号",
    "年日",
    "月初フラグ",
    "月末フラグ",
    "祝日フラグ",
    "店休フラグ",
    "給料日フラグ",
    "lag_1",
    "lag_7",
    "lag_14",
    "moving_avg_7",
    "moving_avg_14",
    "moving_std_7",
    "客数前日差",
]


def parse_date(value: str) -> date:
    value = str(value).strip()
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"日付の形式が不正です: {value}")


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        missing_list = ", ".join(missing)
        raise ValueError(f"必要な列が見つかりません: {missing_list}")


def main() -> None:
    df = pd.read_csv(INPUT_PATH, encoding=OUTPUT_ENCODING)
    ensure_columns(df, [DATE_COLUMN, TARGET_COLUMN] + FEATURE_COLUMNS)

    df[DATE_COLUMN] = df[DATE_COLUMN].map(parse_date)
    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    model = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
    )
    model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.get_booster().save_model(str(MODEL_PATH))


if __name__ == "__main__":
    main()
