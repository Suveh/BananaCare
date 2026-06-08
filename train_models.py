"""
BananaCare — Price Forecasting Model Training
==============================================
CO3554 Data Management Project | Index: 22/ENG/152
Author: Sivalingam S.

Trains both Prophet and Holt-Winters models for all 5 banana varieties.
Evaluates on a held-out test set and saves the best model per variety.

Usage:
    python train_models.py

Outputs:
    models/prophet_<variety>.pkl   — Trained Prophet model
    models/hw_<variety>.pkl        — Trained Holt-Winters model
    models/best_<variety>.pkl      — Best model per variety (used by API)
    evaluation_report.csv          — Model comparison table
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_PATH     = "master_banana_prices.csv"
MODELS_DIR    = "models"
TEST_WEEKS    = 10      # weeks held out for evaluation
FORECAST_WEEKS = 4      # how far ahead to forecast
VARIETIES     = ["Ambul", "Kolikuttu", "Seeni", "Anamalu", "Ambun"]

os.makedirs(MODELS_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["ds"])
    df = df.dropna(subset=["ds"]).sort_values("ds").reset_index(drop=True)
    return df

# ─────────────────────────────────────────────
# PROPHET TRAINING
# ─────────────────────────────────────────────
def build_prophet_holidays():
    """Define COVID lockdown and 2022 economic crisis as special events."""
    covid = pd.DataFrame({
        "holiday":      "covid_lockdown",
        "ds":           pd.date_range("2020-03-16", "2021-06-30", freq="W"),
        "lower_window": 0,
        "upper_window": 0,
    })
    crisis = pd.DataFrame({
        "holiday":      "economic_crisis_2022",
        "ds":           pd.date_range("2022-04-01", "2022-12-31", freq="W"),
        "lower_window": 0,
        "upper_window": 0,
    })
    return pd.concat([covid, crisis], ignore_index=True)


def train_prophet(series_df, holidays, n_future=FORECAST_WEEKS):
    """
    Train a Prophet model on the given series.
    series_df must have columns: ds, y
    Returns: fitted model, forecast DataFrame
    """
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.3,
        seasonality_prior_scale=10,
        interval_width=0.95,
        holidays=holidays,
    )
    model.fit(series_df)
    future   = model.make_future_dataframe(periods=n_future, freq="W")
    forecast = model.predict(future)
    return model, forecast


def evaluate_prophet(train_df, test_df, holidays):
    """Train on train_df, predict test period, return metrics."""
    model, _ = train_prophet(train_df, holidays, n_future=TEST_WEEKS + FORECAST_WEEKS)
    future   = model.make_future_dataframe(periods=TEST_WEEKS + FORECAST_WEEKS, freq="W")
    forecast = model.predict(future)
    preds_df = forecast[forecast["ds"] > train_df["ds"].max()].head(TEST_WEEKS)
    preds    = np.clip(preds_df["yhat"].values, 0, None)[: len(test_df)]
    actual   = test_df["y"].values[: len(preds)]
    mae      = mean_absolute_error(actual, preds)
    rmse     = np.sqrt(mean_squared_error(actual, preds))
    mape     = (np.abs(actual - preds) / np.clip(actual, 0.01, None)).mean() * 100
    return mae, rmse, mape

# ─────────────────────────────────────────────
# HOLT-WINTERS TRAINING
# ─────────────────────────────────────────────
def train_hw(values):
    """
    Fit best Holt-Winters model on the given numpy array.
    Tries seasonal (period=52) → seasonal (period=26) → trend-only.
    Returns: fitted model
    """
    s = pd.Series(values).interpolate().ffill().bfill().clip(lower=0.01).values
    for cfg in [
        dict(trend="add", seasonal="add", seasonal_periods=52, damped_trend=True),
        dict(trend="add", seasonal="add", seasonal_periods=26, damped_trend=True),
        dict(trend="add", seasonal="add", seasonal_periods=13),
        dict(trend="add", damped_trend=True),
        dict(trend="add"),
    ]:
        try:
            return ExponentialSmoothing(s, **cfg).fit(optimized=True)
        except Exception:
            continue
    return ExponentialSmoothing(s).fit()


def evaluate_hw(train_vals, test_vals):
    """Train HW on train_vals, forecast TEST_WEEKS, return metrics."""
    model  = train_hw(train_vals)
    preds  = np.clip(model.forecast(TEST_WEEKS), 0, None)
    actual = pd.Series(test_vals).ffill().bfill().values
    n      = min(len(actual), len(preds))
    mae    = np.abs(actual[:n] - preds[:n]).mean()
    rmse   = np.sqrt(((actual[:n] - preds[:n]) ** 2).mean())
    mape   = (np.abs(actual[:n] - preds[:n]) / np.clip(actual[:n], 0.01, None)).mean() * 100
    return mae, rmse, mape

# ─────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────
def main():
    print("=" * 65)
    print("BananaCare — Price Forecasting Model Training")
    print("=" * 65)

    master   = load_data()
    holidays = build_prophet_holidays()
    results  = []

    for variety in VARIETIES:
        print(f"\n{'─' * 55}")
        print(f"  Variety: {variety}")

        # ── Prepare series ──────────────────────────────────
        df = (
            master[["ds", variety]]
            .dropna()
            .rename(columns={variety: "y"})
            .sort_values("ds")
            .reset_index(drop=True)
        )
        raw_vals = master[variety].values.astype(float)

        train_df   = df.iloc[:-TEST_WEEKS]
        test_df    = df.iloc[-TEST_WEEKS:]
        train_vals = raw_vals[:-TEST_WEEKS]
        test_vals  = raw_vals[-TEST_WEEKS:]

        print(f"  Train: {len(train_df)} weeks | Test: {TEST_WEEKS} weeks")

        # ── Prophet ─────────────────────────────────────────
        p_mae, p_rmse, p_mape = evaluate_prophet(train_df, test_df, holidays)
        prophet_model, prophet_forecast = train_prophet(df, holidays)
        next4_prophet = (
            prophet_forecast.tail(FORECAST_WEEKS)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
            .copy()
        )
        next4_prophet[["yhat", "yhat_lower", "yhat_upper"]] = (
            next4_prophet[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0).round(2)
        )
        joblib.dump(prophet_model, f"{MODELS_DIR}/prophet_{variety.lower()}.pkl")

        print(f"\n  Prophet  — MAE: Rs.{p_mae:.1f} | RMSE: Rs.{p_rmse:.1f} | MAPE: {p_mape:.1f}%")

        # ── Holt-Winters ────────────────────────────────────
        hw_mae, hw_rmse, hw_mape = evaluate_hw(train_vals, test_vals)
        hw_model_full = train_hw(raw_vals)
        hw_forecast   = np.clip(hw_model_full.forecast(FORECAST_WEEKS), 0, None)
        last_date     = master["ds"].max()
        hw_dates      = pd.date_range(last_date + pd.Timedelta(weeks=1), periods=FORECAST_WEEKS, freq="W")
        joblib.dump(hw_model_full, f"{MODELS_DIR}/hw_{variety.lower()}.pkl")

        print(f"  Holt-Winters — MAE: Rs.{hw_mae:.1f} | RMSE: Rs.{hw_rmse:.1f} | MAPE: {hw_mape:.1f}%")

        # ── Select best model ────────────────────────────────
        if p_mape <= hw_mape:
            best = "Prophet"
            joblib.dump(prophet_model, f"{MODELS_DIR}/best_{variety.lower()}.pkl")
            best_forecast = next4_prophet[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_dict("records")
        else:
            best = "Holt-Winters"
            joblib.dump(hw_model_full, f"{MODELS_DIR}/best_{variety.lower()}.pkl")
            best_forecast = [
                {"ds": str(d.date()), "yhat": round(v, 2), "yhat_lower": None, "yhat_upper": None}
                for d, v in zip(hw_dates, hw_forecast)
            ]

        print(f"\n  ✅ Best model: {best}")
        print(f"  📈 4-Week Forecast ({best}):")
        for row in best_forecast:
            ds  = row["ds"] if isinstance(row["ds"], str) else str(row["ds"])[:10]
            lo  = f"Rs.{row['yhat_lower']:.0f}–" if row["yhat_lower"] else ""
            hi  = f"Rs.{row['yhat_upper']:.0f}" if row["yhat_upper"] else ""
            ci  = f"  ({lo}{hi})" if lo or hi else ""
            print(f"     {ds}  →  Rs.{row['yhat']:.0f}{ci}")

        results.append({
            "variety":        variety,
            "prophet_mae":    round(p_mae, 2),
            "prophet_rmse":   round(p_rmse, 2),
            "prophet_mape":   round(p_mape, 1),
            "hw_mae":         round(hw_mae, 2),
            "hw_rmse":        round(hw_rmse, 2),
            "hw_mape":        round(hw_mape, 1),
            "best_model":     best,
        })

    # ── Print summary table ──────────────────────────────
    print(f"\n{'=' * 65}")
    print("MODEL COMPARISON SUMMARY")
    print(f"{'=' * 65}")
    print(f"{'Variety':<12} {'Prophet MAPE':>14} {'HW MAPE':>10} {'Winner':>14}")
    print("─" * 55)
    for r in results:
        print(f"{r['variety']:<12} {r['prophet_mape']:>12.1f}%  {r['hw_mape']:>8.1f}%  {r['best_model']:>14}")

    # ── Save evaluation report ───────────────────────────
    report_df = pd.DataFrame(results)
    report_df.to_csv("evaluation_report.csv", index=False)
    print(f"\nEvaluation report saved: evaluation_report.csv")
    print("All models saved to: models/")
    print("\nTraining complete! ✅")


if __name__ == "__main__":
    main()
