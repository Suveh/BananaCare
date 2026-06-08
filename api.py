"""
BananaCare — Price Forecasting API
====================================
CO3554 Data Management Project | Index: 22/ENG/152
Author: Sivalingam S.

Flask REST API that loads trained models and serves 4-week price forecasts.
The mobile app (React Native) calls these endpoints.

Usage:
    pip install flask prophet statsmodels joblib
    python api.py

Endpoints:
    GET  /health                        — Health check
    GET  /forecast/<variety>            — 4-week forecast for one variety
    GET  /forecast/all                  — 4-week forecast for all 5 varieties
    GET  /varieties                     — List of available varieties
    GET  /latest-prices                 — Most recent actual prices
    POST /forecast/custom               — Custom variety + horizon forecast
"""

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from flask import Flask, jsonify, request

warnings.filterwarnings("ignore")

app = Flask(__name__)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODELS_DIR  = "models"
DATA_PATH   = "master_banana_prices.csv"
VARIETIES   = ["Ambul", "Kolikuttu", "Seeni", "Anamalu", "Ambun"]
UNITS       = {
    "Ambul":     "Rs/kg",
    "Kolikuttu": "Rs/kg",
    "Seeni":     "Rs/kg",
    "Anamalu":   "Rs/fruit",
    "Ambun":     "Rs/fruit",
}

# ─────────────────────────────────────────────
# MODEL CACHE — load once at startup
# ─────────────────────────────────────────────
MODEL_CACHE = {}

def load_model(variety: str):
    """Load best model for variety from disk, cache in memory."""
    key = variety.lower()
    if key not in MODEL_CACHE:
        model_path = os.path.join(MODELS_DIR, f"best_{key}.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}. Run train_models.py first."
            )
        MODEL_CACHE[key] = joblib.load(model_path)
    return MODEL_CACHE[key]


def load_master_data():
    """Load the historical price dataset."""
    df = pd.read_csv(DATA_PATH, parse_dates=["ds"])
    return df.dropna(subset=["ds"]).sort_values("ds").reset_index(drop=True)


# ─────────────────────────────────────────────
# FORECASTING LOGIC
# ─────────────────────────────────────────────
def get_forecast(variety: str, n_weeks: int = 4) -> dict:
    """
    Generate n_weeks forecast for the given variety.
    Auto-detects whether the saved model is Prophet or Holt-Winters.
    Returns dict with forecast data + metadata.
    """
    variety_title = variety.title()
    if variety_title not in VARIETIES:
        variety_title = next(
            (v for v in VARIETIES if v.lower() == variety.lower()), None
        )
    if variety_title is None:
        raise ValueError(f"Unknown variety: {variety}. Valid: {VARIETIES}")

    model = load_model(variety_title)
    model_type = type(model).__name__

    # ── Prophet model ────────────────────────
    if "Prophet" in model_type:
        future   = model.make_future_dataframe(periods=n_weeks, freq="W")
        forecast = model.predict(future)
        rows     = forecast.tail(n_weeks)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        rows["yhat"]       = rows["yhat"].clip(lower=0).round(2)
        rows["yhat_lower"] = rows["yhat_lower"].clip(lower=0).round(2)
        rows["yhat_upper"] = rows["yhat_upper"].clip(lower=0).round(2)

        forecast_list = [
            {
                "week":        i + 1,
                "date":        row["ds"].strftime("%Y-%m-%d"),
                "date_label":  row["ds"].strftime("%d %b %Y"),
                "forecast":    round(row["yhat"], 2),
                "lower_bound": round(row["yhat_lower"], 2),
                "upper_bound": round(row["yhat_upper"], 2),
            }
            for i, (_, row) in enumerate(rows.iterrows())
        ]

    # ── Holt-Winters model ───────────────────
    else:
        fvals      = np.clip(model.forecast(n_weeks), 0, None)
        master     = load_master_data()
        last_date  = master["ds"].max()
        fdates     = pd.date_range(last_date + pd.Timedelta(weeks=1), periods=n_weeks, freq="W")

        forecast_list = [
            {
                "week":        i + 1,
                "date":        d.strftime("%Y-%m-%d"),
                "date_label":  d.strftime("%d %b %Y"),
                "forecast":    round(float(v), 2),
                "lower_bound": None,
                "upper_bound": None,
            }
            for i, (d, v) in enumerate(zip(fdates, fvals))
        ]

    # ── Trend direction ──────────────────────
    first_val = forecast_list[0]["forecast"]
    last_val  = forecast_list[-1]["forecast"]
    if last_val > first_val * 1.02:
        trend = "rising"
    elif last_val < first_val * 0.98:
        trend = "falling"
    else:
        trend = "stable"

    return {
        "variety":    variety_title,
        "unit":       UNITS[variety_title],
        "model_used": model_type,
        "trend":      trend,
        "weeks":      n_weeks,
        "generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast":   forecast_list,
    }

# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":  "ok",
        "service": "BananaCare Price Forecasting API",
        "version": "1.0.0",
        "models_loaded": list(MODEL_CACHE.keys()),
    })


@app.route("/varieties", methods=["GET"])
def varieties():
    return jsonify({
        "varieties": [
            {"name": v, "unit": UNITS[v]} for v in VARIETIES
        ]
    })


@app.route("/forecast/<variety>", methods=["GET"])
def forecast_variety(variety):
    """
    GET /forecast/ambul
    GET /forecast/ambul?weeks=8
    """
    try:
        n_weeks = int(request.args.get("weeks", 4))
        n_weeks = max(1, min(n_weeks, 12))  # clamp to 1–12
        result  = get_forecast(variety, n_weeks)
        return jsonify({"success": True, "data": result})
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 404
    except FileNotFoundError as e:
        return jsonify({"success": False, "error": str(e)}), 503
    except Exception as e:
        return jsonify({"success": False, "error": f"Internal error: {e}"}), 500


@app.route("/forecast/all", methods=["GET"])
def forecast_all():
    """
    GET /forecast/all
    GET /forecast/all?weeks=4
    Returns forecasts for all 5 banana varieties.
    """
    try:
        n_weeks = int(request.args.get("weeks", 4))
        n_weeks = max(1, min(n_weeks, 12))
        results = {}
        for v in VARIETIES:
            results[v] = get_forecast(v, n_weeks)
        return jsonify({"success": True, "data": results})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/latest-prices", methods=["GET"])
def latest_prices():
    """
    GET /latest-prices
    Returns the most recent actual recorded price per variety.
    Each variety independently uses its own last valid data point.
    """
    try:
        master = load_master_data()
        prices = {}
        for v in VARIETIES:
            # Get the last row where this specific variety has a valid price
            valid_rows = master[master[v].notna()]
            if valid_rows.empty:
                prices[v] = {"price": None, "unit": UNITS[v], "week": None, "date": None}
                continue
            last = valid_rows.iloc[-1]
            prices[v] = {
                "price": round(float(last[v]), 2),
                "unit":  UNITS[v],
                "week":  int(last["week"]),
                "year":  int(last["year"]),
                "date":  str(last.get("date", "")),
            }
        # Overall as_of_date = latest date across all varieties
        as_of = master["ds"].max().strftime("%Y-%m-%d")
        return jsonify({
            "success": True,
            "data": {
                "as_of_date": as_of,
                "prices":     prices,
            }
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/forecast/custom", methods=["POST"])
def forecast_custom():
    """
    POST /forecast/custom
    Body: {"variety": "ambul", "weeks": 6}
    """
    try:
        body    = request.get_json()
        variety = body.get("variety", "")
        n_weeks = int(body.get("weeks", 4))
        n_weeks = max(1, min(n_weeks, 12))
        result  = get_forecast(variety, n_weeks)
        return jsonify({"success": True, "data": result})
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("BananaCare Forecasting API — Starting up...")
    print("Pre-loading all models...")
    for v in VARIETIES:
        try:
            load_model(v)
            print(f"  ✅ {v} model loaded")
        except FileNotFoundError:
            print(f"  ⚠️  {v} model not found — run train_models.py first")

    print("\nAPI running at http://localhost:5000")
    print("Endpoints:")
    print("  GET  /health")
    print("  GET  /varieties")
    print("  GET  /forecast/<variety>   e.g. /forecast/ambul")
    print("  GET  /forecast/all")
    print("  GET  /latest-prices")
    print("  POST /forecast/custom")
    print()
    app.run(debug=False, host="0.0.0.0", port=5000)
