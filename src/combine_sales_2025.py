from __future__ import annotations

import calendar
import csv
import json
import re
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SourceFile:
    path: Path
    start_date: str


DOWNLOAD_DIR = Path("data/download")
OUTPUT_PATH = Path("data/combined/売上集計_2025年度_集計売上.csv")
HOLIDAY_API_URL = "https://holidays-jp.github.io/api/v1/date.json"
HOLIDAY_API_TIMEOUT = 10
FILENAME_RE = re.compile(r"売上集計_(\d{8})-\d{8}\.csv")
INPUT_ENCODING = "cp932"
OUTPUT_ENCODING = "utf-8-sig"
DROP_COLUMNS = {
    "クレジットカード(Airペイ タッチ)支払合計額",
    "ポイント(ホットペッパーグルメ)支払合計額",
    "クレジットカード(Airペイ)支払合計額",
    "UnionPay 銀聯(Airペイ)支払合計額",
    "iD(Airペイ)支払合計額",
    "QUICPay(Airペイ)支払合計額",
    "交通系電子マネー(Airペイ)支払合計額",
    "QR決済(Airペイ QR)支払合計額",
    "請求書払い(売掛)支払合計額",
    "QR決済(Airペイ)支払合計額",
    "クレジットダミ支払合計額",
}


def list_sources(download_dir: Path) -> list[SourceFile]:
    sources: list[SourceFile] = []
    for path in download_dir.glob("売上集計_*.csv"):
        match = FILENAME_RE.fullmatch(path.name)
        if not match:
            continue
        sources.append(SourceFile(path=path, start_date=match.group(1)))
    return sorted(sources, key=lambda item: item.start_date)


def iter_rows(path: Path) -> Iterable[list[str]]:
    with path.open("r", encoding=INPUT_ENCODING, newline="") as file:
        reader = csv.reader(file)
        for row in reader:
            if row:
                yield row


def parse_date(value: str) -> date:
    value = value.strip()
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"日付の形式が不正です: {value}")


def fetch_holidays_from_api(dates: list[date]) -> dict[date, list[str]]:
    if not dates:
        return {}
    try:
        with urllib.request.urlopen(HOLIDAY_API_URL, timeout=HOLIDAY_API_TIMEOUT) as resp:
            payload = json.load(resp)
    except Exception:
        return {}
    date_set = set(dates)
    labels: dict[date, list[str]] = {}
    for key, name in payload.items():
        try:
            holiday_date = parse_date(key)
        except ValueError:
            continue
        if holiday_date in date_set:
            labels[holiday_date] = [str(name)]
    return labels


def is_business_day(target: date, holidays: dict[date, list[str]]) -> bool:
    if target.weekday() >= 5:
        return False
    return target not in holidays


def adjust_to_previous_business_day(
    target: date, holidays: dict[date, list[str]]
) -> date:
    current = target
    while not is_business_day(current, holidays):
        current -= timedelta(days=1)
    return current


def payday_dates_for_month(
    year: int, month: int, holidays: dict[date, list[str]]
) -> set[date]:
    _, last_day = calendar.monthrange(year, month)
    payday_25 = adjust_to_previous_business_day(date(year, month, 25), holidays)
    payday_end = adjust_to_previous_business_day(date(year, month, last_day), holidays)
    return {payday_25, payday_end}


def to_int(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


def calc_moving_average(values: list[int], window: int, index: int) -> float:
    start = index - window
    if start < 0:
        return 0.0
    window_values = values[start:index]
    if not window_values:
        return 0.0
    return sum(window_values) / len(window_values)


def calc_moving_std(values: list[int], window: int, index: int) -> float:
    start = index - window
    if start < 0:
        return 0.0
    window_values = values[start:index]
    if not window_values:
        return 0.0
    avg = sum(window_values) / len(window_values)
    variance = sum((value - avg) ** 2 for value in window_values) / len(window_values)
    return variance**0.5


def combine_sources(sources: list[SourceFile], output_path: Path) -> None:
    if not sources:
        raise FileNotFoundError("集計ファイルが見つかりません。")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    header: list[str] | None = None
    keep_indices: list[int] | None = None
    last_date: datetime | None = None
    base_rows: list[list[str]] = []

    for source in sources:
        rows = iter_rows(source.path)
        try:
            source_header = next(rows)
        except StopIteration:
            continue
        if header is None:
            header = source_header
            missing = DROP_COLUMNS.difference(header)
            if missing:
                missing_list = ", ".join(sorted(missing))
                raise ValueError(f"削除対象の列が見つかりません: {missing_list}")
            keep_indices = [
                index
                for index, name in enumerate(header)
                if name not in DROP_COLUMNS
            ]
        elif source_header != header:
            raise ValueError(f"ヘッダーが一致しません: {source.path}")
        if keep_indices is None:
            raise RuntimeError("列の絞り込み設定が初期化されていません。")

        for row in rows:
            current_date = datetime.strptime(row[0], "%Y%m%d")
            if last_date is not None:
                gap_days = (current_date - last_date).days
                if gap_days > 1:
                    zero_row = ["0"] * len(keep_indices)
                    for offset in range(1, gap_days):
                        fill_date = (last_date + timedelta(days=offset)).strftime(
                            "%Y%m%d"
                        )
                        zero_row[0] = fill_date
                        base_rows.append(zero_row.copy())
            base_rows.append([row[index] for index in keep_indices])
            last_date = current_date

    if header is None or keep_indices is None:
        raise RuntimeError("集計対象のヘッダーが見つかりません。")

    date_index = 0
    base_dates = [parse_date(row[date_index]) for row in base_rows]
    holidays = fetch_holidays_from_api(base_dates)
    guest_index = None
    for idx, name in enumerate([header[index] for index in keep_indices]):
        if name == "客数":
            guest_index = idx
            break
    if guest_index is None:
        raise ValueError("客数列が見つかりません。")

    guest_counts = [to_int(row[guest_index]) for row in base_rows]

    feature_header = [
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

    with output_path.open("w", encoding=OUTPUT_ENCODING, newline="") as file:
        writer = csv.writer(file)
        base_header = [header[index] for index in keep_indices]
        writer.writerow(base_header + feature_header)
        for idx, row in enumerate(base_rows):
            target_date = base_dates[idx]
            weekday = target_date.weekday()
            is_weekend = 1 if weekday >= 5 else 0
            is_month_start = 1 if target_date.day == 1 else 0
            next_day = target_date + timedelta(days=1)
            is_month_end = 1 if next_day.month != target_date.month else 0
            holiday_labels = holidays.get(target_date, [])
            is_store_closed = 1 if guest_counts[idx] == 0 else 0
            payday_dates = payday_dates_for_month(
                target_date.year, target_date.month, holidays
            )
            is_payday = 1 if target_date in payday_dates else 0
            lag_1 = guest_counts[idx - 1] if idx >= 1 else 0
            lag_7 = guest_counts[idx - 7] if idx >= 7 else 0
            lag_14 = guest_counts[idx - 14] if idx >= 14 else 0
            moving_avg_7 = calc_moving_average(guest_counts, 7, idx)
            moving_avg_14 = calc_moving_average(guest_counts, 14, idx)
            moving_std_7 = calc_moving_std(guest_counts, 7, idx)
            diff_1 = guest_counts[idx] - lag_1

            feature_row = [
                weekday,
                is_weekend,
                target_date.month,
                target_date.day,
                target_date.year,
                target_date.isocalendar().week,
                target_date.timetuple().tm_yday,
                is_month_start,
                is_month_end,
                1 if holiday_labels else 0,
                is_store_closed,
                is_payday,
                lag_1,
                lag_7,
                lag_14,
                f"{moving_avg_7:.2f}",
                f"{moving_avg_14:.2f}",
                f"{moving_std_7:.2f}",
                diff_1,
            ]
            writer.writerow(row + [str(value) for value in feature_row])


def main() -> None:
    sources = list_sources(DOWNLOAD_DIR)
    combine_sources(sources, OUTPUT_PATH)


if __name__ == "__main__":
    main()
