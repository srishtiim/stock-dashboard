# 📊 Stock Data Intelligence Dashboard — Full PRD for Antigravity

> **Purpose:** This is a complete, end-to-end specification for building a Stock Data Intelligence Dashboard as a software internship assignment. Follow every section in order. Do not skip any step. This document is the single source of truth.

---

## 🧭 Project Overview

| Field | Detail |
|---|---|
| **Project Name** | Stock Data Intelligence Dashboard |
| **Language** | Python |
| **Backend** | FastAPI |
| **Database** | SQLite (via SQLAlchemy) |
| **Frontend** | Single HTML file with Chart.js |
| **Data Source** | `yfinance` Python library |
| **Deployment Target** | Render.com |
| **ML Feature** | Linear Regression price prediction (scikit-learn) |

---

## 📁 Exact Folder Structure to Create

```
stock-dashboard/
│
├── main.py
├── database.py
├── fetch_data.py
│
├── routes/
│   ├── __init__.py
│   ├── stocks.py
│   └── compare.py
│
├── static/
│   └── index.html
│
├── stock_data.db          ← auto-created at runtime, do NOT pre-create
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📦 requirements.txt

Create this file exactly as shown:

```
fastapi
uvicorn[standard]
pandas
numpy
yfinance
scikit-learn
sqlalchemy
requests
python-multipart
```

---

## 🗃️ Step 1 — database.py

This file sets up the SQLite database and defines the table schema using SQLAlchemy.

```python
# database.py

from sqlalchemy import create_engine, Column, String, Float, Date, Integer
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./stock_data.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class StockRecord(Base):
    __tablename__ = "stock_records"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, index=True)
    date = Column(Date)
    open = Column(Float)
    high = Column(Float)
    low = Column(Float)
    close = Column(Float)
    volume = Column(Float)
    daily_return = Column(Float)
    moving_avg_7 = Column(Float)
    volatility_score = Column(Float)


def create_tables():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

---

## 📥 Step 2 — fetch_data.py

This script fetches real stock data for 10 Indian companies from Yahoo Finance, computes all required metrics, and populates the SQLite database.

**Stocks to fetch:** RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, WIPRO.NS, ICICIBANK.NS, BAJFINANCE.NS, SBIN.NS, AXISBANK.NS, LTIM.NS

```python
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
```

---

## 🛣️ Step 3 — routes/stocks.py

All core API endpoints live here.

```python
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
```

---

## 🔀 Step 4 — routes/compare.py

```python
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
```

---

## 🚀 Step 5 — main.py

```python
# main.py

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from routes.stocks import router as stocks_router
from routes.compare import router as compare_router
from database import create_tables

app = FastAPI(
    title="Stock Data Intelligence Dashboard",
    description="A mini fintech platform with real Indian stock data, REST APIs, and ML predictions.",
    version="1.0.0",
)

# Create DB tables on startup
create_tables()

# Mount static folder for frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

# Include routers
app.include_router(stocks_router)
app.include_router(compare_router)


@app.get("/")
def serve_dashboard():
    """Serves the frontend dashboard."""
    return FileResponse("static/index.html")


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Stock Dashboard API is running."}
```

---

## 🎨 Step 6 — static/index.html (Full Frontend Dashboard)

Build a **single-file** frontend dashboard. Use the following exact specification:

### Design Direction
- **Theme:** Dark financial terminal aesthetic — deep navy/charcoal background, electric green/cyan accents, monospaced data feel but with modern card layouts
- **Font:** Use Google Fonts — `'Space Mono'` for numbers/labels, `'DM Sans'` for headings and UI text
- **Color Palette:**
  - Background: `#0a0e1a`
  - Card background: `#111827`
  - Accent/primary: `#00d4aa` (teal-green)
  - Accent secondary: `#3b82f6` (blue)
  - Danger/loss: `#ef4444`
  - Text primary: `#f1f5f9`
  - Text muted: `#64748b`
- **Layout:** Two-column — left sidebar (company list + gainers/losers), right main panel (chart + summary cards)

### Functional Requirements the HTML must implement:

1. **On page load:** Call `GET /companies` and render a clickable list in the left sidebar
2. **On company click:** Call `GET /data/{symbol}?days=30` and render a Chart.js line chart of closing prices
3. **Time filter buttons:** "30 Days", "90 Days", "180 Days" — each re-fetches data with the correct `?days=` param
4. **Summary cards:** On company click, also call `GET /summary/{symbol}` and show 52-week high, low, avg close, volatility score
5. **Prediction toggle:** A button "Show ML Prediction" that calls `GET /predict/{symbol}` and overlays a dashed prediction line on the chart in a different color
6. **Gainers/Losers section:** On load, call `GET /gainers-losers` and render a small panel at the bottom of the sidebar
7. **Compare mode:** A "Compare" button that lets the user pick a second stock and calls `GET /compare?symbol1=X&symbol2=Y`, then renders two lines on the same chart
8. **Moving average toggle:** A checkbox to overlay the 7-day moving average line on the chart
9. **API base URL:** Use a JS variable `const API_BASE = ""` (empty string = same origin) so it works both locally and on Render without changes

### Chart.js Configuration:
- Use Chart.js v4 from CDN: `https://cdn.jsdelivr.net/npm/chart.js`
- Main close price line: color `#00d4aa`, fill with subtle gradient below the line
- Moving avg line: color `#3b82f6`, dashed, no fill
- Prediction line: color `#f59e0b` (amber), dashed, with distinct point markers
- All charts must have: responsive true, smooth tension 0.3, no point dots on main line (radius 0), tooltips showing date + price

---

## 📄 Step 7 — README.md

Write a complete README with the following sections:

```markdown
# 📊 Stock Data Intelligence Dashboard

> A mini fintech platform built as part of the JarNox internship assignment.

## 🚀 Live Demo
[Link to Render deployment]

## 🧰 Tech Stack
- Python, FastAPI, SQLite, SQLAlchemy
- yfinance for real NSE stock data
- scikit-learn for ML price prediction
- Chart.js for frontend visualization

## ⚡ Quick Setup

### 1. Clone & install
git clone <your-repo>
cd stock-dashboard
pip install -r requirements.txt

### 2. Populate the database
python fetch_data.py

### 3. Run the server
uvicorn main:app --reload

### 4. Open in browser
http://localhost:8000

## 📡 API Reference

| Endpoint | Method | Description |
|---|---|---|
| /companies | GET | List all companies |
| /data/{symbol}?days=30 | GET | Last N days of stock data |
| /summary/{symbol} | GET | 52-week high, low, avg close |
| /compare?symbol1=X&symbol2=Y | GET | Compare two stocks |
| /predict/{symbol} | GET | 7-day ML price prediction |
| /gainers-losers | GET | Top 3 gainers and losers |

📖 Interactive Swagger docs: http://localhost:8000/docs

## 📊 Custom Metric — Volatility Score
Beyond the required metrics (daily return, 7-day MA, 52-week high/low),
I added a **Volatility Score** — a 7-day rolling standard deviation of daily 
returns. This captures how "risky" a stock has been recently, which is a key 
concept in quantitative finance.

## 🧠 ML Prediction
A Linear Regression model trained on historical closing prices generates a 
7-day forward forecast. While not production-grade, it demonstrates how ML 
can be layered on top of time-series financial data.

## 📁 Project Structure
[paste your folder tree here]
```

---

## 🌐 Step 8 — Render Deployment Config

Create a file called `render.yaml` in the root:

```yaml
services:
  - type: web
    name: stock-dashboard
    runtime: python
    buildCommand: "pip install -r requirements.txt && python fetch_data.py"
    startCommand: "uvicorn main:app --host 0.0.0.0 --port $PORT"
    envVars:
      - key: PYTHON_VERSION
        value: 3.11.0
```

> ⚠️ **Important:** The `buildCommand` runs `fetch_data.py` automatically during deployment so the database is pre-populated on Render.

---

## ✅ Final Checklist Before Submission

- [ ] `python fetch_data.py` runs without errors
- [ ] `uvicorn main:app --reload` starts without errors
- [ ] `http://localhost:8000/docs` shows Swagger UI with all endpoints
- [ ] `http://localhost:8000/` loads the dashboard
- [ ] All 6 API endpoints return valid JSON
- [ ] Charts render correctly for at least 3 different stocks
- [ ] ML prediction line appears on chart when toggled
- [ ] GitHub repo has: `main.py`, `requirements.txt`, `README.md`
- [ ] Render deployment is live and URL is added to README
- [ ] README explains the Volatility Score custom metric clearly

---

## 🚫 Things Antigravity Must NOT Do

- Do NOT use `async def` with SQLAlchemy synchronous sessions — keep all route functions as regular `def`
- Do NOT use relative imports in route files — always use `from database import ...`
- Do NOT hardcode any stock symbols in the frontend JS — always fetch from `/companies`
- Do NOT create a separate CSS file — keep everything inside `index.html` in a `<style>` tag
- Do NOT use React or any JS framework — plain HTML/CSS/JS only
- Do NOT add authentication — this is a public dashboard
- Do NOT use `async` SQLAlchemy — use the synchronous `SessionLocal` defined in database.py

---

*End of PRD. Build in the order: database.py → fetch_data.py → routes/stocks.py → routes/compare.py → main.py → static/index.html → README.md → render.yaml*
