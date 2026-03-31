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
