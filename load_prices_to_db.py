"""
BananaCare — Load Historical Prices into PostgreSQL
=====================================================
CO3554 Data Management Project | Index: 22/ENG/152

Run this AFTER database_setup.sql to populate the
historical_prices table with all 305 weeks of HARTI data.

Usage:
    pip install psycopg2-binary pandas
    python load_prices_to_db.py
"""

import pandas as pd
import psycopg2
from psycopg2.extras import execute_batch

# ── Database connection — update these to match your setup ──
DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "database": "bananacare",
    "user":     "postgres",
    "password": "Suveh@2002", 
}

DATA_PATH = "master_banana_prices.csv"

VARIETY_COLUMNS = {
    "Ambul":     "Ambul",
    "Kolikuttu": "Kolikuttu",
    "Seeni":     "Seeni",
    "Anamalu":   "Anamalu",
    "Ambun":     "Ambun",
}

def main():
    print("Connecting to PostgreSQL...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor()

    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH, parse_dates=["ds"])
    df = df.dropna(subset=["ds"]).sort_values(["year","week"]).reset_index(drop=True)
    print(f"  Rows loaded: {len(df)}")

    # Get variety IDs from DB
    cur.execute("SELECT id, name FROM banana_varieties")
    variety_map = {name: vid for vid, name in cur.fetchall()}
    print(f"  Varieties in DB: {variety_map}")

    # Insert all historical prices
    rows_inserted = 0
    for variety_name, col in VARIETY_COLUMNS.items():
        variety_id = variety_map.get(variety_name)
        if not variety_id:
            print(f"  WARNING: {variety_name} not found in banana_varieties table")
            continue

        records = []
        for _, row in df.iterrows():
            price = row.get(col)
            if pd.isna(price):
                continue
            records.append((
                variety_id,
                int(row["week"]),
                int(row["year"]),
                row["ds"].date() if pd.notna(row["ds"]) else None,
                round(float(price), 2),
            ))

        if records:
            execute_batch(cur, """
                INSERT INTO historical_prices
                    (variety_id, week_number, year, price_date, price)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (variety_id, week_number, year) DO UPDATE
                    SET price = EXCLUDED.price,
                        price_date = EXCLUDED.price_date
            """, records)
            rows_inserted += len(records)
            print(f"  {variety_name}: {len(records)} weeks inserted")

    conn.commit()
    cur.close()
    conn.close()

    print(f"\nDone! Total rows inserted: {rows_inserted}")
    print("You can now query: SELECT * FROM historical_prices LIMIT 10;")

if __name__ == "__main__":
    main()
