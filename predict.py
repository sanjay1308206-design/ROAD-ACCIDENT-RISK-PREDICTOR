"""
src/predict.py — Inference pipeline for Road Accident Risk Predictor.

Exposes:
    PredictionPipeline   — class to load model once and run predictions
    predict_single()     — convenience function for one-off predictions
"""

import os
import joblib
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH    = os.path.join(BASE_DIR, "models", "xgb_accident_risk.joblib")
ENCODER_PATH  = os.path.join(BASE_DIR, "models", "label_encoder.joblib")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "feature_columns.joblib")

# ─── Feature encoding maps (must match train.py) ─────────────────────────────
WEATHER_MAP = {
    "clear": 0, "windy": 1, "rainy": 2, "foggy": 3, "snowy": 4
}
ROAD_MAP = {
    "residential": 0, "urban": 1, "intersection": 2, "rural": 3, "highway": 4
}


# ─── Input schema ─────────────────────────────────────────────────────────────
@dataclass
class AccidentInput:
    latitude:  float
    longitude: float
    hour:      int         # 0-23
    weather:   str         # clear | rainy | foggy | snowy | windy
    road_type: str         # highway | urban | rural | residential | intersection


# ─── Prediction result ────────────────────────────────────────────────────────
@dataclass
class PredictionResult:
    risk_level:   str                    # Low | Medium | High
    probability:  float                  # probability of predicted class
    probabilities: Dict[str, float]      # all class probabilities
    features_used: Dict[str, Any]        # feature vector used


# ─── Pipeline class ───────────────────────────────────────────────────────────
class PredictionPipeline:
    """
    Loads XGBoost model + encoder once; provides fast .predict() method.
    Thread-safe for use in FastAPI.
    """

    def __init__(self):
        self._model       = None
        self._label_enc   = None
        self._feature_cols = None

    def load(self):
        """Load model artifacts from disk. Call once at startup."""
        for path, name in [
            (MODEL_PATH,    "XGBoost model"),
            (ENCODER_PATH,  "LabelEncoder"),
            (FEATURES_PATH, "Feature columns"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{name} not found at {path}. Run `python src/train.py` first."
                )

        self._model        = joblib.load(MODEL_PATH)
        self._label_enc    = joblib.load(ENCODER_PATH)
        self._feature_cols = joblib.load(FEATURES_PATH)
        print(f"[Pipeline] Model loaded — classes: {list(self._label_enc.classes_)}")

    # ── Feature engineering (mirrors train.py) ───────────────────────────────
    @staticmethod
    def _hour_bucket(hour: int) -> int:
        if hour >= 22 or hour <= 5:  return 0
        if 6 <= hour <= 9:            return 1
        if 10 <= hour <= 16:          return 2
        return 3

    def _build_feature_vector(self, inp: AccidentInput) -> Dict[str, Any]:
        weather   = inp.weather.lower().strip()
        road_type = inp.road_type.lower().strip()
        hour      = int(inp.hour)

        features = {
            "latitude":    float(inp.latitude),
            "longitude":   float(inp.longitude),
            "hour":        hour,
            "is_night":    int(hour >= 22 or hour <= 5),
            "is_rainy":    int(weather in ("rainy", "snowy")),
            "is_foggy":    int(weather == "foggy"),
            "hour_bucket": self._hour_bucket(hour),
            "weather_enc": WEATHER_MAP.get(weather, 0),
            "road_enc":    ROAD_MAP.get(road_type, 1),
        }
        return features

    def predict(self, inp: AccidentInput) -> PredictionResult:
        """Run full inference pipeline and return structured result."""
        if self._model is None:
            self.load()

        features      = self._build_feature_vector(inp)
        feature_vector = np.array(
            [features.get(col) for col in self._feature_cols], dtype=float
        ).reshape(1, -1)

        pred_idx      = int(self._model.predict(feature_vector)[0])
        proba_arr     = self._model.predict_proba(feature_vector)[0]

        risk_level    = self._label_enc.inverse_transform([pred_idx])[0]
        probability   = float(proba_arr[pred_idx])
        probabilities = {
            cls: float(proba_arr[i])
            for i, cls in enumerate(self._label_enc.classes_)
        }

        return PredictionResult(
            risk_level    = risk_level,
            probability   = round(probability, 4),
            probabilities = {k: round(v, 4) for k, v in probabilities.items()},
            features_used = features,
        )


# ─── Singleton instance (shared across FastAPI app) ───────────────────────────
pipeline = PredictionPipeline()


# ─── Convenience function ─────────────────────────────────────────────────────
def predict_single(
    latitude: float,
    longitude: float,
    hour: int,
    weather: str,
    road_type: str,
) -> PredictionResult:
    """One-shot prediction helper — loads model on first call."""
    inp = AccidentInput(
        latitude=latitude,
        longitude=longitude,
        hour=hour,
        weather=weather,
        road_type=road_type,
    )
    return pipeline.predict(inp)


# ─── CLI test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = predict_single(
        latitude=12.97,
        longitude=77.59,
        hour=23,
        weather="rainy",
        road_type="highway",
    )
    print(f"\nRisk Level   : {result.risk_level}")
    print(f"Probability  : {result.probability:.2%}")
    print(f"All probs    : {result.probabilities}")
    print(f"Features     : {result.features_used}")