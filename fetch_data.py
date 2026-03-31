# fetch_data.py

import yfinance as yf
import pandas as pd
import numpy as np
from database import engine, create_tables, StockRecord, SessionLocal
from sqlalchemy.orm import Session
import datetime

SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "WIPRO.NS",
    "ICICIBANK.NS", "BAJFINANCE.NS", "SBIN.NS", "AXISBANK.NS", "LTIM.NS"
]

def fetch_and_store():
    create_tables()
    db: Session = SessionLocal()

    # Clear existing records to avoid duplicates on re-run
    db.query(StockRecord).delete()
    db.commit()

    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=400)  # ~13 months for 52-week calc

    for symbol in SYMBOLS:
        print(f"Fetching {symbol}...")
        try:
            df = yf.download(symbol, start=str(start_date), end=str(end_date), auto_adjust=True)

            if df.empty:
                print(f"  WARNING: No data for {symbol}, skipping.")
                continue

            df.reset_index(inplace=True)

            # Flatten MultiIndex columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] if col[1] == '' or col[1] == symbol else col[0] for col in df.columns]

            df.rename(columns={"Date": "date", "Open": "open", "High": "high",
                                "Low": "low", "Close": "close", "Volume": "volume"}, inplace=True)

            # Drop rows with missing essential values
            df.dropna(subset=["open", "close", "high", "low"], inplace=True)

            # --- Computed Metrics ---
            # 1. Daily Return = (CLOSE - OPEN) / OPEN
            df["daily_return"] = (df["close"] - df["open"]) / df["open"]

            # 2. 7-day Moving Average of Close
            df["moving_avg_7"] = df["close"].rolling(window=7).mean()

            # 3. Volatility Score = 7-day rolling std of daily returns (custom metric)
            df["volatility_score"] = df["daily_return"].rolling(window=7).std()

            # Insert into DB
            for _, row in df.iterrows():
                record = StockRecord(
                    symbol=symbol,
                    date=row["date"].date() if hasattr(row["date"], "date") else row["date"],
                    open=round(float(row["open"]), 2),
                    high=round(float(row["high"]), 2),
                    low=round(float(row["low"]), 2),
                    close=round(float(row["close"]), 2),
                    volume=float(row["volume"]) if not np.isnan(row["volume"]) else 0.0,
                    daily_return=round(float(row["daily_return"]), 6) if not np.isnan(row["daily_return"]) else None,
                    moving_avg_7=round(float(row["moving_avg_7"]), 2) if not np.isnan(row["moving_avg_7"]) else None,
                    volatility_score=round(float(row["volatility_score"]), 6) if not np.isnan(row["volatility_score"]) else None,
                )
                db.add(record)

            db.commit()
            print(f"  Stored {len(df)} records for {symbol}")

        except Exception as e:
            print(f"  ERROR for {symbol}: {e}")
            db.rollback()

    db.close()
    print("\n✅ All data fetched and stored successfully.")


if __name__ == "__main__":
    fetch_and_store()
