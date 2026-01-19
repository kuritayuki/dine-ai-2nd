from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import lightning.pytorch as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

INPUT_PATH = Path("data/combined/売上集計_2025年度_集計売上.csv")
MODEL_PATH = Path("data/model/guest_count_tft.ckpt")
OUTPUT_ENCODING = "utf-8-sig"
TARGET_COLUMN = "客数"
DATE_COLUMN = "集計期間"
FORECAST_DAYS = 7
MAX_ENCODER_LENGTH = 60
MAX_PREDICTION_LENGTH = FORECAST_DAYS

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

KNOWN_REAL_FEATURES = [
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
    "給料日フラグ",
]

UNKNOWN_REAL_FEATURES = [
    "店休フラグ",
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

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN].map(parse_date))
    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)
    df["time_idx"] = (df[DATE_COLUMN] - df[DATE_COLUMN].min()).dt.days
    df["series_id"] = "guest"

    max_time_idx = df["time_idx"].max()
    training_cutoff = max_time_idx - MAX_PREDICTION_LENGTH

    training = TimeSeriesDataSet(
        df[df["time_idx"] <= training_cutoff],
        time_idx="time_idx",
        target=TARGET_COLUMN,
        group_ids=["series_id"],
        max_encoder_length=MAX_ENCODER_LENGTH,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        time_varying_known_reals=["time_idx"] + KNOWN_REAL_FEATURES,
        time_varying_unknown_reals=[TARGET_COLUMN] + UNKNOWN_REAL_FEATURES,
        target_normalizer=GroupNormalizer(groups=["series_id"]),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        df,
        predict=True,
        stop_randomization=True,
    )

    batch_size = 64
    train_loader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

    pl.seed_everything(42)
    trainer = pl.Trainer(
        max_epochs=30,
        accelerator="cpu",
        enable_checkpointing=False,
        logger=False,
        enable_model_summary=False,
    )

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.03,
        hidden_size=16,
        attention_head_size=2,
        dropout=0.1,
        hidden_continuous_size=8,
        loss=QuantileLoss(),
    )

    trainer.fit(tft, train_loader, val_loader)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(str(MODEL_PATH))


if __name__ == "__main__":
    main()
