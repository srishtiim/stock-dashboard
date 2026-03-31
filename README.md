# 📊 Stock Data Intelligence Dashboard

> A mini fintech platform built as part of the JarNox internship assignment.

## 🚀 Live Demo
[Link to Render deployment]

## 🧰 Tech Stack
- **Backend:** Python, FastAPI, SQLite, SQLAlchemy
- **Data Source:** `yfinance` for real NSE stock data
- **ML Engine:** `scikit-learn` for Linear Regression price prediction
- **Frontend:** Plain HTML5, CSS3 (Vanilla), and Chart.js v4

## ⚡ Quick Setup

### 1. Clone & install
```bash
git clone <your-repo>
cd stock-dashboard
pip install -r requirements.txt
```

### 2. Populate the database
```bash
python fetch_data.py
```

### 3. Run the server
```bash
uvicorn main:app --reload
```

### 4. Open in browser
[http://localhost:8000](http://localhost:8000)

## 📡 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/companies` | GET | List all available companies in the DB |
| `/data/{symbol}?days=30` | GET | Last N days of stock time-series data |
| `/summary/{symbol}` | GET | 52-week high, low, avg close, and volatility |
| `/gainers-losers` | GET | Top 3 gainers and losers based on last available returns |
| `/compare?symbol1=X&symbol2=Y` | GET | Performance comparison between two stocks |
| `/predict/{symbol}`| GET | 7-day ML price prediction using Linear Regression |

📖 **Interactive Swagger docs:** [http://localhost:8000/docs](http://localhost:8000/docs)

## 📊 Custom Metric — Volatility Score
Beyond the standard metrics, I implemented a **Volatility Score**. This is calculated as a **7-day rolling standard deviation of daily returns**. In quantitative finance, this metric helps identify the relative risk of a stock over a short window, allowing investors to gauge price stability.

## 🧠 ML Prediction
The dashboard features an integrated ML engine that uses **Linear Regression** to analyze historical closing prices. It generates a 7-day forward forecast. While intended for demonstration, it showcases how time-series data can be used to model future trends in a financial application.

## 📁 Project Structure
```
stock-dashboard/
├── main.py                # FastAPI entry point
├── database.py            # SQLAlchemy setup and models
├── fetch_data.py          # Data ingestion script (yfinance)
├── routes/
│   ├── __init__.py
│   ├── stocks.py          # Core stock APIs
│   └── compare.py         # Comparison and analytics APIs
├── static/
│   └── index.html         # Single-file dashboard frontend
├── README.md
├── requirements.txt
└── .gitignore
```
