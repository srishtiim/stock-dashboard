# routes/stocks.py

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func
from database import get_db, StockRecord
import numpy as np
from sklearn.linear_model import LinearRegression
from datetime import date, timedelta
import pandas as pd

router = APIRouter()

SYMBOL_NAMES = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "WIPRO.NS": "Wipro",
    "ICICIBANK.NS": "ICICI Bank",
    "BAJFINANCE.NS": "Bajaj Finance",
    "SBIN.NS": "State Bank of India",
    "AXISBANK.NS": "Axis Bank",
    "LTIM.NS": "LTIMindtree",
}


# ─── GET /companies ───────────────────────────────────────────────────────────
@router.get("/companies")
def get_companies(db: Session = Depends(get_db)):
    """Returns a list of all available companies in the database."""
    symbols = db.query(StockRecord.symbol).distinct().all()
    return [
        {"symbol": s[0], "name": SYMBOL_NAMES.get(s[0], s[0])}
        for s in symbols
    ]


# ─── GET /data/{symbol} ───────────────────────────────────────────────────────
@router.get("/data/{symbol}")
def get_stock_data(symbol: str, days: int = 30, db: Session = Depends(get_db)):
    """Returns last N days of stock data for a given symbol (default: 30)."""
    cutoff = date.today() - timedelta(days=days)
    records = (
        db.query(StockRecord)
        .filter(StockRecord.symbol == symbol, StockRecord.date >= cutoff)
        .order_by(StockRecord.date.asc())
        .all()
    )
    if not records:
        raise HTTPException(status_code=404, detail=f"No data found for symbol: {symbol}")

    return [
        {
            "date": str(r.date),
            "open": r.open,
            "high": r.high,
            "low": r.low,
            "close": r.close,
            "volume": r.volume,
            "daily_return": r.daily_return,
            "moving_avg_7": r.moving_avg_7,
            "volatility_score": r.volatility_score,
        }
        for r in records
    ]


# ─── GET /summary/{symbol} ────────────────────────────────────────────────────
@router.get("/summary/{symbol}")
def get_summary(symbol: str, db: Session = Depends(get_db)):
    """Returns 52-week high, low, average close, and latest volatility score."""
    cutoff_52w = date.today() - timedelta(weeks=52)
    records = (
        db.query(StockRecord)
        .filter(StockRecord.symbol == symbol, StockRecord.date >= cutoff_52w)
        .all()
    )
    if not records:
        raise HTTPException(status_code=404, detail=f"No data found for symbol: {symbol}")

    closes = [r.close for r in records if r.close is not None]
    vol_scores = [r.volatility_score for r in records if r.volatility_score is not None]

    return {
        "symbol": symbol,
        "name": SYMBOL_NAMES.get(symbol, symbol),
        "52_week_high": round(max(r.high for r in records), 2),
        "52_week_low": round(min(r.low for r in records), 2),
        "avg_close": round(sum(closes) / len(closes), 2),
        "avg_volatility_score": round(sum(vol_scores) / len(vol_scores), 6) if vol_scores else None,
        "data_points": len(records),
    }


# ─── GET /gainers-losers ──────────────────────────────────────────────────────
@router.get("/gainers-losers")
def get_gainers_losers(db: Session = Depends(get_db)):
    """Returns top 3 gainers and top 3 losers based on yesterday's daily return."""
    yesterday = date.today() - timedelta(days=2)
    records = (
        db.query(StockRecord)
        .filter(StockRecord.date >= yesterday, StockRecord.daily_return != None)
        .all()
    )

    if not records:
        # Fallback: use most recent available date
        latest_date = db.query(func.max(StockRecord.date)).scalar()
        records = db.query(StockRecord).filter(StockRecord.date == latest_date).all()

    sorted_records = sorted(records, key=lambda r: r.daily_return or 0, reverse=True)

    return {
        "gainers": [
            {"symbol": r.symbol, "name": SYMBOL_NAMES.get(r.symbol, r.symbol),
             "daily_return": round(r.daily_return * 100, 2)}
            for r in sorted_records[:3]
        ],
        "losers": [
            {"symbol": r.symbol, "name": SYMBOL_NAMES.get(r.symbol, r.symbol),
             "daily_return": round(r.daily_return * 100, 2)}
            for r in sorted_records[-3:]
        ],
    }


# ─── GET /predict/{symbol} ────────────────────────────────────────────────────
@router.get("/predict/{symbol}")
def predict_price(symbol: str, db: Session = Depends(get_db)):
    """Returns a 7-day price prediction using Linear Regression on closing prices."""
    records = (
        db.query(StockRecord)
        .filter(StockRecord.symbol == symbol)
        .order_by(StockRecord.date.asc())
        .all()
    )
    if len(records) < 30:
        raise HTTPException(status_code=400, detail="Not enough data for prediction (need 30+ records).")

    closes = np.array([r.close for r in records]).reshape(-1, 1)
    X = np.arange(len(closes)).reshape(-1, 1)

    model = LinearRegression()
    model.fit(X, closes)

    future_X = np.arange(len(closes), len(closes) + 7).reshape(-1, 1)
    predictions = model.predict(future_X).flatten()

    last_date = records[-1].date
    future_dates = [str(last_date + timedelta(days=i + 1)) for i in range(7)]

    return {
        "symbol": symbol,
        "predicted_prices": [
            {"date": d, "predicted_close": round(float(p), 2)}
            for d, p in zip(future_dates, predictions)
        ],
    }
