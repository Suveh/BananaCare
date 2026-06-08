"""
BananaCare — Fix Anamalu & Ambun Data Issue
============================================
Run this script ONCE to fix the corrupted Anamalu/Ambun data
in weeks 14-18 of 2026 and retrain those two models.

Usage:
    python fix_anamalu_ambun.py
"""

import pandas as pd
import numpy as np
import joblib
import warnings
import os

from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

MODELS_DIR = "models"
DATA_PATH  = "master_banana_prices.csv"

print("Loading master dataset...")
df = pd.read_csv(DATA_PATH, parse_dates=["ds"])
df = df.dropna(subset=["ds"]).sort_values("ds").reset_index(drop=True)

# Weeks 14-18 of 2026: HARTI switched label to "Imported Anamalu" (per bunch)
# Price jumped from ~Rs.37/fruit to ~Rs.270/bunch — wrong unit, exclude
bad_mask = (df["year"] == 2026) & (df["week"] >= 14)
df.loc[bad_mask, "Anamalu"] = np.nan
df.loc[bad_mask, "Ambun"]   = np.nan

df.to_csv(DATA_PATH, index=False)
print(f"✅ Master dataset corrected: {DATA_PATH}")

def fit_hw(values):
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

FORECAST_WEEKS = 4

for variety in ["Anamalu", "Ambun"]:
    print(f"\nRetraining {variety}...")
    raw   = df[variety].values.astype(float)
    model = fit_hw(raw)
    fvals = np.clip(model.forecast(FORECAST_WEEKS), 0, None)

    # Use last valid date (week 13, 2026) as base
    last_valid_ds = df[df[variety].notna()]["ds"].max()
    fdates = pd.date_range(last_valid_ds + pd.Timedelta(weeks=1),
                           periods=FORECAST_WEEKS, freq="W")

    print(f"  4-week forecast (from week 13, 2026):")
    for d, v in zip(fdates, fvals):
        print(f"    {d.strftime('%d %b %Y')} → Rs. {v:.2f}")

    for fname in [f"hw_{variety.lower()}.pkl", f"best_{variety.lower()}.pkl"]:
        joblib.dump(model, os.path.join(MODELS_DIR, fname))
    print(f"  ✅ Models saved")

print("\n" + "="*50)
print("VERIFICATION — All latest valid prices:")
for v in ["Ambul","Kolikuttu","Seeni","Anamalu","Ambun"]:
    last = df[df[v].notna()].iloc[-1]
    print(f"  {v:<12}: Rs.{last[v]:.2f}  (Year {int(last['year'])}, Week {int(last['week'])})")

print("\n✅ Fix complete!")
print("\nRestart your API:")
print("  Ctrl+C  →  python api.py")
print("\nExpected results after fix:")
print("  /forecast/anamalu → ~Rs. 37-39 per fruit")
print("  /forecast/ambun   → ~Rs. 52-55 per fruit")
