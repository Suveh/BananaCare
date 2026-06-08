# BananaCare — Price Forecasting Module
### CO3554 Data Management Project | Index: 22/ENG/152

---

## Overview
This module implements **Model B** of the BananaCare system — a time-series 
price forecasting engine for 5 Sri Lankan banana varieties using HARTI wholesale 
market data (2019–2026, ~305 weeks).

Two models are trained per variety:
- **Prophet** (Facebook/Meta) — handles COVID gaps & economic crisis changepoints
- **Holt-Winters** (Triple Exponential Smoothing) — classical seasonal forecasting

The better-performing model (by MAPE on a 10-week held-out test set) is 
automatically selected as the production model.

---

## Files

| File | Description |
|------|-------------|
| `train_models.py` | Train + evaluate all models, save to `models/` |
| `api.py` | Flask REST API — serves forecasts to the mobile app |
| `master_banana_prices.csv` | Merged 2019–2026 HARTI wholesale price data |
| `models/prophet_<variety>.pkl` | Trained Prophet model |
| `models/hw_<variety>.pkl` | Trained Holt-Winters model |
| `models/best_<variety>.pkl` | Best model (used by API) |
| `evaluation_report.csv` | MAE / RMSE / MAPE comparison table |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Train Models

```bash
python train_models.py
```

This will:
1. Load `master_banana_prices.csv`
2. Split into train (all data minus last 10 weeks) and test (last 10 weeks)
3. Train Prophet and Holt-Winters for all 5 varieties
4. Evaluate both on the test set (MAE, RMSE, MAPE)
5. Save the best model per variety
6. Print a comparison summary table
7. Save `evaluation_report.csv`

---

## Run the API

```bash
python api.py
```

API runs at `http://localhost:5000`

### Endpoints

#### Health Check
```
GET /health
```

#### List Varieties
```
GET /varieties
```

#### Forecast One Variety
```
GET /forecast/ambul
GET /forecast/kolikuttu?weeks=8
```

#### Forecast All Varieties (4 weeks)
```
GET /forecast/all
```

**Example response:**
```json
{
  "success": true,
  "data": {
    "variety": "Ambul",
    "unit": "Rs/kg",
    "model_used": "Prophet",
    "trend": "falling",
    "forecast": [
      {
        "week": 1,
        "date": "2026-05-04",
        "date_label": "04 May 2026",
        "forecast": 104.20,
        "lower_bound": 73.10,
        "upper_bound": 135.30
      },
      ...
    ]
  }
}
```

#### Latest Actual Prices
```
GET /latest-prices
```

#### Custom Forecast
```
POST /forecast/custom
Content-Type: application/json
{"variety": "seeni", "weeks": 6}
```

---

## Model Results Summary

| Variety | Prophet MAPE | HW MAPE | Winner |
|---------|-------------|---------|--------|
| Ambul | 24.0% | 12.9% | Holt-Winters |
| Kolikuttu | 41.6% | 12.3% | Holt-Winters |
| Seeni | 18.9% | 6.4% | Holt-Winters |
| Anamalu | 51.4% | 44.5% | Holt-Winters |
| Ambun | 48.2% | 40.8% | Holt-Winters |

> **Note:** Holt-Winters outperforms Prophet for the current test period (early 2026).
> This is because prices have been relatively stable in early 2026, which favors
> Holt-Winters' seasonal pattern recognition. Prophet's advantage is stronger during
> volatile periods (COVID, 2022 economic crisis).

---

## Data Sources

- **HARTI Weekly Food Commodities Bulletins** (2019–2026)
- Source: Hector Kobbekaduwa Agrarian Research and Training Institute
- URL: https://www.harti.gov.lk
- Table 14: Colombo Wholesale Prices (Rs/Kg or Rs/Piece)

---

## Integration with Mobile App (React Native)

In your React Native app, call the API like this:

```javascript
// Fetch 4-week forecast for Ambul banana
const response = await fetch('http://YOUR_SERVER_IP:5000/forecast/ambul');
const data = await response.json();

if (data.success) {
  const forecast = data.data.forecast;
  // forecast[0].date_label = "03 May 2026"
  // forecast[0].forecast   = 104.20
  // forecast[0].trend      = "falling"
}
```

---

## PostgreSQL Storage Schema

```sql
-- Store forecasts in your PostgreSQL database
CREATE TABLE price_forecasts (
    id           SERIAL PRIMARY KEY,
    variety      VARCHAR(20) NOT NULL,
    forecast_date DATE NOT NULL,
    week_number  INTEGER,
    predicted_price DECIMAL(10,2),
    lower_bound  DECIMAL(10,2),
    upper_bound  DECIMAL(10,2),
    model_used   VARCHAR(20),
    trend        VARCHAR(10),
    generated_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE historical_prices (
    id           SERIAL PRIMARY KEY,
    week_number  INTEGER,
    year         INTEGER,
    price_date   DATE,
    ambul_price  DECIMAL(10,2),
    kolikuttu_price DECIMAL(10,2),
    seeni_price  DECIMAL(10,2),
    anamalu_price DECIMAL(10,2),
    ambun_price  DECIMAL(10,2),
    source       VARCHAR(50) DEFAULT 'HARTI'
);
```
