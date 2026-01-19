# dine-ai-2nd

客数の集計・特徴量生成・予測用スクリプト集。

## セットアップ

```bash
poetry lock --no-update
poetry install --no-root
```

## 特徴量付きCSVの作成

```bash
poetry run python src/combine_sales_2025.py
```

## 学習

```bash
poetry run python src/train_guest_count_lgbm.py
poetry run python src/train_guest_count_xgb.py
poetry run python src/train_guest_count_catboost.py
poetry run python src/train_guest_count_tft.py
```

## 予測（7日先）

```bash
poetry run python src/predict_guest_count_lgbm.py
poetry run python src/predict_guest_count_xgb.py
poetry run python src/predict_guest_count_catboost.py
poetry run python src/predict_guest_count_tft.py
```

## 評価

```bash
poetry run python src/evaluate_guest_count_predictions.py
poetry run python src/compare_model_scores.py
```

## 出力

- 特徴量付きCSV: `data/combined/売上集計_2025年度_集計売上.csv`
- 学習済みモデル: `data/model/guest_count_lgbm.txt`, `data/model/guest_count_xgb.json`, `data/model/guest_count_catboost.cbm`, `data/model/guest_count_tft.ckpt`
- 予測CSV: `data/prediction/客数予測_LightGBM_YYYYMMDD-YYYYMMDD.csv`, `data/prediction/客数予測_XGBoost_YYYYMMDD-YYYYMMDD.csv`, `data/prediction/客数予測_CatBoost_YYYYMMDD-YYYYMMDD.csv`, `data/prediction/客数予測_TFT_YYYYMMDD-YYYYMMDD.csv`
- 評価CSV: `data/prediction/評価指標_LightGBM.csv`, `data/prediction/評価指標_xgb.csv`, `data/prediction/評価指標_catboost.csv`, `data/prediction/評価指標_tft.csv`
- 評価グラフ: `data/graphs/{モデル名}_timeseries.png`, `data/graphs/{モデル名}_scatter.png`, `data/graphs/{モデル名}_residuals.png`
- 比較表: `data/prediction/比較表_総合スコア.csv`

## 補足

- 祝日フラグは `holidays-jp` API を使用します（実行時にネットワークが必要）。
- 店休フラグは `客数=0` の日を基準にし、将来予測では木曜日を店休扱いにしています。
