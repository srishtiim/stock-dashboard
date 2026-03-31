# routes/compare.py

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from database import get_db, StockRecord
from datetime import date, timedelta

router = APIRouter()


@router.get("/compare")
def compare_stocks(
    symbol1: str = Query(..., description="First stock symbol e.g. INFY.NS"),
    symbol2: str = Query(..., description="Second stock symbol e.g. TCS.NS"),
    days: int = Query(30, description="Number of days to compare"),
    db: Session = Depends(get_db),
):
    """Compare two stocks' closing price performance over N days."""
    cutoff = date.today() - timedelta(days=days)

    def fetch(symbol):
        records = (
            db.query(StockRecord)
            .filter(StockRecord.symbol == symbol, StockRecord.date >= cutoff)
            .order_by(StockRecord.date.asc())
            .all()
        )
        if not records:
            raise HTTPException(status_code=404, detail=f"No data for {symbol}")
        return [{"date": str(r.date), "close": r.close, "daily_return": r.daily_return} for r in records]

    data1 = fetch(symbol1)
    data2 = fetch(symbol2)

    avg_return1 = sum(r["daily_return"] for r in data1 if r["daily_return"]) / len(data1)
    avg_return2 = sum(r["daily_return"] for r in data2 if r["daily_return"]) / len(data2)

    return {
        "symbol1": {"symbol": symbol1, "data": data1, "avg_daily_return": round(avg_return1 * 100, 4)},
        "symbol2": {"symbol": symbol2, "data": data2, "avg_daily_return": round(avg_return2 * 100, 4)},
        "winner": symbol1 if avg_return1 > avg_return2 else symbol2,
    }
