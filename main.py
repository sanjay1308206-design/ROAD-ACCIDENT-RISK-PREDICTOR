"""
api/main.py — FastAPI backend for Road Accident Risk Predictor.

Endpoints:
    GET  /           → health check
    GET  /health     → detailed health status
    POST /predict    → full prediction with explanation & recommendation
    GET  /options    → valid input options for frontend dropdowns

Run:
    uvicorn api.main:app --reload --port 8000
"""

import os
import sys
import time
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.graph import run_prediction_pipeline
from src.predict import pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("accident_risk_api")


# ─── Lifespan (startup/shutdown) ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup so first request isn't slow."""
    logger.info("Loading prediction model…")
    try:
        pipeline.load()
        logger.info("Model loaded successfully.")
    except FileNotFoundError as e:
        logger.error(f"Model not found: {e}. Run `python src/train.py` first.")
    yield
    logger.info("Shutting down API.")


# ─── App init ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Road Accident Risk Predictor API",
    description=(
        "Multi-agent XGBoost system that predicts road accident risk "
        "(Low / Medium / High) and provides human-readable explanations "
        "and safety recommendations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response schemas ───────────────────────────────────────────────
class PredictRequest(BaseModel):
    latitude:  float = Field(..., ge=-90,  le=90,   example=12.97,  description="Latitude (-90 to 90)")
    longitude: float = Field(..., ge=-180, le=180,  example=77.59,  description="Longitude (-180 to 180)")
    hour:      int   = Field(..., ge=0,    le=23,   example=23,     description="Hour of day (0–23)")
    weather:   str   = Field(..., example="rainy",   description="clear | rainy | foggy | snowy | windy")
    road_type: str   = Field(..., example="highway", description="highway | urban | rural | residential | intersection")

    @validator("weather")
    def validate_weather(cls, v):
        valid = {"clear", "rainy", "foggy", "snowy", "windy"}
        v = v.lower().strip()
        if v not in valid:
            raise ValueError(f"weather must be one of {valid}")
        return v

    @validator("road_type")
    def validate_road_type(cls, v):
        valid = {"highway", "urban", "rural", "residential", "intersection"}
        v = v.lower().strip()
        if v not in valid:
            raise ValueError(f"road_type must be one of {valid}")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "latitude":  28.61,
                "longitude": 77.20,
                "hour":      23,
                "weather":   "foggy",
                "road_type": "highway"
            }
        }


class PredictResponse(BaseModel):
    status:          str
    risk_level:      str
    probability:     float
    probabilities:   Dict[str, float]
    explanation:     str
    recommendation:  str
    data_warnings:   List[str]
    processing_ms:   float
    input_received:  Dict[str, Any]


class HealthResponse(BaseModel):
    status:        str
    model_loaded:  bool
    version:       str
    uptime_info:   str


# ─── Middleware: request timing ────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = str(round((time.time() - start) * 1000, 2))
    return response


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "AI Road Accident Risk Predictor",
        "version": "1.0.0",
        "docs":    "/docs",
        "status":  "running"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    return HealthResponse(
        status       = "healthy" if pipeline._model is not None else "degraded",
        model_loaded = pipeline._model is not None,
        version      = "1.0.0",
        uptime_info  = "Model ready for inference" if pipeline._model else "Model not loaded — run train.py"
    )


@app.get("/options", tags=["Metadata"])
async def get_options():
    """Return valid input options for UI dropdowns."""
    return {
        "weather_options":   ["clear", "rainy", "foggy", "snowy", "windy"],
        "road_type_options": ["highway", "urban", "rural", "residential", "intersection"],
        "hour_range":        {"min": 0, "max": 23},
        "coordinate_range":  {
            "latitude":  {"min": -90,  "max": 90},
            "longitude": {"min": -180, "max": 180},
        }
    }


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict(request: PredictRequest):
    """
    Run the full multi-agent prediction pipeline.

    Returns risk level (Low/Medium/High), explanation of contributing factors,
    and contextual safety recommendations.
    """
    if pipeline._model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python src/train.py` to train and save the model."
        )

    start_ms = time.time() * 1000

    try:
        result = run_prediction_pipeline(
            latitude  = request.latitude,
            longitude = request.longitude,
            hour      = request.hour,
            weather   = request.weather,
            road_type = request.road_type,
        )
    except Exception as e:
        logger.error(f"Prediction pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction pipeline failed: {str(e)}")

    elapsed_ms = round(time.time() * 1000 - start_ms, 2)

    logger.info(
        f"Prediction | risk={result['risk_level']} | prob={result['probability']:.3f} "
        f"| weather={request.weather} | road={request.road_type} | hour={request.hour} "
        f"| {elapsed_ms}ms"
    )

    return PredictResponse(
        status         = "success",
        risk_level     = result["risk_level"],
        probability    = result["probability"],
        probabilities  = result["probabilities"],
        explanation    = result["explanation"],
        recommendation = result["recommendation"],
        data_warnings  = result["data_errors"],
        processing_ms  = elapsed_ms,
        input_received = {
            "latitude":  request.latitude,
            "longitude": request.longitude,
            "hour":      request.hour,
            "weather":   request.weather,
            "road_type": request.road_type,
        }
    )


# ─── Global exception handler ─────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)}
    )


# ─── Dev server entry ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)