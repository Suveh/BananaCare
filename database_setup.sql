-- ============================================================
-- BananaCare PostgreSQL Database Setup
-- CO3554 Data Management Project | Index: 22/ENG/152
-- Author: Sivalingam S.
--
-- Run this file once to create all tables.
-- Command: psql -U postgres -d bananacare -f database_setup.sql
-- ============================================================

-- Create database (run this separately if needed)
-- CREATE DATABASE bananacare;

-- ============================================================
-- TABLE 1: users
-- Stores farmers, vendors, and consumers who use the app
-- ============================================================
CREATE TABLE IF NOT EXISTS users (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(100) NOT NULL,
    email       VARCHAR(150) UNIQUE NOT NULL,
    phone       VARCHAR(20),
    role        VARCHAR(20) DEFAULT 'farmer'
                CHECK (role IN ('farmer', 'vendor', 'consumer')),
    created_at  TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- TABLE 2: banana_varieties
-- Reference table for the 5 banana varieties we track
-- ============================================================
CREATE TABLE IF NOT EXISTS banana_varieties (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(50) UNIQUE NOT NULL,
    unit        VARCHAR(20) NOT NULL,   -- 'Rs/kg' or 'Rs/fruit'
    description VARCHAR(200)
);

-- Insert the 5 varieties (only if not already there)
INSERT INTO banana_varieties (name, unit, description)
VALUES
    ('Ambul',     'Rs/kg',    'Most popular variety, widely grown in Sri Lanka'),
    ('Kolikuttu', 'Rs/kg',    'Premium variety, higher market price'),
    ('Seeni',     'Rs/kg',    'Sweet variety, stable market price'),
    ('Anamalu',   'Rs/fruit', 'Large fruit variety, sold per fruit'),
    ('Ambun',     'Rs/fruit', 'Medium fruit variety, sold per fruit')
ON CONFLICT (name) DO NOTHING;

-- ============================================================
-- TABLE 3: historical_prices
-- Stores weekly HARTI wholesale prices (2019-2026)
-- This is your master_banana_prices.csv loaded into the DB
-- ============================================================
CREATE TABLE IF NOT EXISTS historical_prices (
    id          SERIAL PRIMARY KEY,
    variety_id  INT NOT NULL REFERENCES banana_varieties(id),
    week_number INT NOT NULL CHECK (week_number BETWEEN 1 AND 53),
    year        INT NOT NULL CHECK (year BETWEEN 2019 AND 2030),
    price_date  DATE,
    price       DECIMAL(10, 2),
    source      VARCHAR(50) DEFAULT 'HARTI',
    UNIQUE (variety_id, week_number, year)
);

-- ============================================================
-- TABLE 4: price_forecasts
-- Stores model output — predicted prices for future weeks
-- Gets populated every time the API runs a forecast
-- ============================================================
CREATE TABLE IF NOT EXISTS price_forecasts (
    id              SERIAL PRIMARY KEY,
    variety_id      INT NOT NULL REFERENCES banana_varieties(id),
    forecast_date   DATE NOT NULL,
    week_number     INT,
    predicted_price DECIMAL(10, 2),
    lower_bound     DECIMAL(10, 2),
    upper_bound     DECIMAL(10, 2),
    model_used      VARCHAR(50),
    trend           VARCHAR(10) CHECK (trend IN ('rising', 'falling', 'stable')),
    generated_at    TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- TABLE 5: scan_results
-- Stores results from the CNN ripeness detection model
-- (Model A — the image scanning part of BananaCare)
-- ============================================================
CREATE TABLE IF NOT EXISTS scan_results (
    id              SERIAL PRIMARY KEY,
    user_id         INT NOT NULL REFERENCES users(id),
    variety_id      INT REFERENCES banana_varieties(id),
    image_path      VARCHAR(300),           -- path to uploaded image
    days_to_spoil   DECIMAL(5, 1),          -- predicted days until spoilage
    ripeness_stage  VARCHAR(30)             -- 'unripe','ripe','overripe'
                    CHECK (ripeness_stage IN ('unripe', 'nearly_ripe', 'ripe', 'overripe')),
    storage_advice  VARCHAR(200),           -- e.g. "Store at room temperature"
    scanned_at      TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- TABLE 6: selling_recommendations
-- Combines scan result + price forecast into one recommendation
-- This is what the app shows the user: "Sell now" or "Wait"
-- ============================================================
CREATE TABLE IF NOT EXISTS selling_recommendations (
    id              SERIAL PRIMARY KEY,
    user_id         INT NOT NULL REFERENCES users(id),
    variety_id      INT NOT NULL REFERENCES banana_varieties(id),
    forecast_id     INT REFERENCES price_forecasts(id),
    action          VARCHAR(20) NOT NULL
                    CHECK (action IN ('sell_now', 'wait', 'store')),
    current_price   DECIMAL(10, 2),         -- actual price this week
    forecast_price  DECIMAL(10, 2),         -- predicted price next week
    reason          VARCHAR(200),           -- explanation shown in app
    created_at      TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- INDEXES for faster queries
-- ============================================================
CREATE INDEX IF NOT EXISTS idx_hist_variety_year
    ON historical_prices(variety_id, year);

CREATE INDEX IF NOT EXISTS idx_forecast_variety_date
    ON price_forecasts(variety_id, forecast_date);

CREATE INDEX IF NOT EXISTS idx_scan_user
    ON scan_results(user_id);

CREATE INDEX IF NOT EXISTS idx_rec_user
    ON selling_recommendations(user_id, created_at DESC);

-- ============================================================
-- SAMPLE DATA — test with one user and one recommendation
-- ============================================================
INSERT INTO users (name, email, phone, role)
VALUES ('Sivalingam', 'siva@example.com', '0771234567', 'farmer')
ON CONFLICT (email) DO NOTHING;

-- ============================================================
-- USEFUL QUERIES for your project report
-- ============================================================

-- Get latest forecast for all varieties:
-- SELECT bv.name, pf.forecast_date, pf.predicted_price, pf.trend
-- FROM price_forecasts pf
-- JOIN banana_varieties bv ON bv.id = pf.variety_id
-- WHERE pf.generated_at = (SELECT MAX(generated_at) FROM price_forecasts)
-- ORDER BY bv.name;

-- Get price history for Ambul (for plotting in app):
-- SELECT hp.price_date, hp.price
-- FROM historical_prices hp
-- JOIN banana_varieties bv ON bv.id = hp.variety_id
-- WHERE bv.name = 'Ambul'
-- ORDER BY hp.year, hp.week_number;

-- Get all recommendations for a user:
-- SELECT sr.action, bv.name, sr.current_price, sr.forecast_price, sr.reason
-- FROM selling_recommendations sr
-- JOIN banana_varieties bv ON bv.id = sr.variety_id
-- WHERE sr.user_id = 1
-- ORDER BY sr.created_at DESC;
