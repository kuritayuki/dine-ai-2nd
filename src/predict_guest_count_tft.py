from __future__ import annotations

import calendar
import json
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import lightning.pytorch as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer

INPUT_PATH = Path("data/combined/売上集計_2025年度_集計売上.csv")
MODEL_PATH = Path("data/model/guest_count_tft.ckpt")
OUTPUT_DIR = Path("data/prediction")
OUTPUT_ENCODING = "utf-8-sig"
TARGET_COLUMN = "客数"
DATE_COLUMN = "集計期間"
FORECAST_DAYS = 7
MAX_ENCODER_LENGTH = 60
MAX_PREDICTION_LENGTH = FORECAST_DAYS
HOLIDAY_API_URL = "https://holidays-jp.github.io/api/v1/date.json"
HOLIDAY_API_TIMEOUT = 10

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


@dataclass(frozen=True)
class HolidayData:
    flags: dict[date, int]


def parse_date(value: str) -> date:
    value = str(value).strip()
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"日付の形式が不正です: {value}")


def fetch_holiday_flags(dates: list[date]) -> HolidayData:
    if not dates:
        return HolidayData(flags={})
    try:
        with urllib.request.urlopen(HOLIDAY_API_URL, timeout=HOLIDAY_API_TIMEOUT) as resp:
            payload = json.load(resp)
    except Exception:
        payload = {}
    date_set = set(dates)
    flags: dict[date, int] = {target: 0 for target in date_set}
    for key in payload.keys():
        try:
            holiday_date = parse_date(key)
        except ValueError:
            continue
        if holiday_date in flags:
            flags[holiday_date] = 1
    return HolidayData(flags=flags)


def build_date_range(start: date, end: date) -> list[date]:
    days = (end - start).days
    if days < 0:
        return []
    return [start + timedelta(days=offset) for offset in range(days + 1)]


def is_business_day(target: date, holiday_flags: dict[date, int]) -> bool:
    if target.weekday() >= 5:
        return False
    return holiday_flags.get(target, 0) == 0


def adjust_to_previous_business_day(
    target: date, holiday_flags: dict[date, int]
) -> date:
    current = target
    while not is_business_day(current, holiday_flags):
        current -= timedelta(days=1)
    return current


def payday_dates_for_month(
    year: int, month: int, holiday_flags: dict[date, int]
) -> set[date]:
    _, last_day = calendar.monthrange(year, month)
    payday_25 = adjust_to_previous_business_day(date(year, month, 25), holiday_flags)
    payday_end = adjust_to_previous_business_day(
        date(year, month, last_day), holiday_flags
    )
    return {payday_25, payday_end}


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        missing_list = ", ".join(missing)
        raise ValueError(f"必要な列が見つかりません: {missing_list}")


def make_future_rows(
    last_date: date,
    horizon: int,
    holiday_flags: dict[date, int],
) -> pd.DataFrame:
    rows = []
    for offset in range(1, horizon + 1):
        target_date = last_date + timedelta(days=offset)
        weekday = target_date.weekday()
        is_weekend = 1 if weekday >= 5 else 0
        is_month_start = 1 if target_date.day == 1 else 0
        next_day = target_date + timedelta(days=1)
        is_month_end = 1 if next_day.month != target_date.month else 0
        payday_dates = payday_dates_for_month(
            target_date.year, target_date.month, holiday_flags
        )
        is_payday = 1 if target_date in payday_dates else 0
        row = {
            DATE_COLUMN: target_date,
            "曜日": weekday,
            "週末フラグ": is_weekend,
            "月": target_date.month,
            "日": target_date.day,
            "年": target_date.year,
            "週番号": target_date.isocalendar().week,
            "年日": target_date.timetuple().tm_yday,
            "月初フラグ": is_month_start,
            "月末フラグ": is_month_end,
            "祝日フラグ": holiday_flags.get(target_date, 0),
            "店休フラグ": 1 if weekday == 5 else 0,
            "給料日フラグ": is_payday,
            TARGET_COLUMN: 0.0,
        }
        for feature in UNKNOWN_REAL_FEATURES:
            row[feature] = 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(INPUT_PATH, encoding=OUTPUT_ENCODING)
    ensure_columns(df, [DATE_COLUMN, TARGET_COLUMN] + FEATURE_COLUMNS)

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN].map(parse_date))
    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)
    df["time_idx"] = (df[DATE_COLUMN] - df[DATE_COLUMN].min()).dt.days
    df["series_id"] = "guest"

    last_date = df[DATE_COLUMN].iloc[-1]
    future_dates = [last_date + timedelta(days=offset) for offset in range(1, FORECAST_DAYS + 1)]
    range_start = future_dates[0] - timedelta(days=10)
    range_dates = build_date_range(range_start, future_dates[-1])
    holiday_data = fetch_holiday_flags(range_dates)

    future_df = make_future_rows(last_date, FORECAST_DAYS, holiday_data.flags)
    combined = pd.concat([df, future_df], ignore_index=True)
    combined["time_idx"] = (combined[DATE_COLUMN] - combined[DATE_COLUMN].min()).dt.days
    combined["series_id"] = "guest"

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"学習済みモデルが見つかりません: {MODEL_PATH}")

    training = TimeSeriesDataSet(
        df,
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

    prediction_data = TimeSeriesDataSet.from_dataset(
        training,
        combined,
        predict=True,
        stop_randomization=True,
    )

    model = TemporalFusionTransformer.load_from_checkpoint(str(MODEL_PATH))
    model.eval()

    loader = prediction_data.to_dataloader(train=False, batch_size=1, num_workers=0)
    predictions = model.predict(loader).detach().cpu().numpy().reshape(-1)

    output_rows = [
        {DATE_COLUMN: dt.strftime("%Y%m%d"), "予測客数": round(float(pred), 2)}
        for dt, pred in zip(future_dates, predictions, strict=False)
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_name = (
        f"客数予測_TFT_{future_dates[0].strftime('%Y%m%d')}-"
        f"{future_dates[-1].strftime('%Y%m%d')}.csv"
    )
    output_path = OUTPUT_DIR / output_name
    pd.DataFrame(output_rows).to_csv(output_path, index=False, encoding=OUTPUT_ENCODING)


if __name__ == "__main__":
    main()
