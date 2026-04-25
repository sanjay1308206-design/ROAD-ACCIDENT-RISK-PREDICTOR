"""
src/train.py — Fixed XGBoost training pipeline for Road Accident Risk Predictor.

Key fixes:
  - Uses ALL available columns from the rich dataset
  - Handles class imbalance with sample_weight
  - Better feature engineering for new columns
  - Hyperparameter tuning for balanced performance
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
import xgboost as xgb

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH     = os.path.join(BASE_DIR, "data", "accidents.csv")
MODEL_DIR     = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH    = os.path.join(MODEL_DIR, "xgb_accident_risk.joblib")
ENCODER_PATH  = os.path.join(MODEL_DIR, "label_encoder.joblib")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_columns.joblib")


# ─── 1. Data Loading ──────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    required_cols = {"latitude", "longitude", "hour", "weather", "road_type"}
    df = pd.read_csv(path)

    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")

    # Accept either column name for target
    if "accident_severity" in df.columns and "risk_level" not in df.columns:
        df.rename(columns={"accident_severity": "risk_level"}, inplace=True)
        print("[Data] Renamed 'accident_severity' → 'risk_level'")

    if "risk_level" not in df.columns:
        raise ValueError("Need 'risk_level' or 'accident_severity' column.")

    print(f"[Data] Loaded {len(df):,} rows × {df.shape[1]} cols")
    print(f"[Data] Columns: {list(df.columns)}")
    return df


# ─── 2. Preprocessing ─────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop rows missing critical columns
    critical = ["hour", "weather", "road_type", "risk_level"]
    before = len(df)
    df.dropna(subset=critical, inplace=True)
    if len(df) < before:
        print(f"[Preprocess] Dropped {before - len(df)} rows with nulls")

    # Normalise string columns
    for col in ["weather", "road_type"]:
        df[col] = df[col].str.lower().str.strip()

    # Optional columns — normalise if present
    for col in ["traffic_density", "visibility", "city", "day_of_week"]:
        if col in df.columns:
            df[col] = df[col].str.lower().str.strip()

    # Fill numeric nulls
    for col in ["latitude", "longitude", "speed_limit", "vehicle_count"]:
        if col in df.columns and df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    print(f"[Preprocess] Clean dataset: {len(df):,} rows")
    print(f"[Preprocess] Class distribution:\n{df['risk_level'].value_counts().to_string()}")
    return df


# ─── 3. Feature Engineering ──────────────────────────────────────────────────
# Ordinal encodings ordered by risk contribution
WEATHER_MAP = {
    "clear": 0, "windy": 1, "rainy": 2, "rain": 2, "foggy": 3, "fog": 3, "snowy": 4, "snow": 4
}
ROAD_MAP = {
    "residential": 0, "urban": 1, "intersection": 2, "rural": 3, "highway": 4
}
DENSITY_MAP = {
    "low": 0, "medium": 1, "high": 2
}
VISIBILITY_MAP = {
    "high": 0, "medium": 1, "low": 2      # inverted — low visibility = higher risk
}
DAY_MAP = {
    "mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6
}
CITY_RISK_MAP = {
    # Approximate accident frequency index per city
    "delhi": 5, "mumbai": 4, "kolkata": 4, "hyderabad": 3,
    "bangalore": 3, "chennai": 3, "pune": 2, "ahmedabad": 2,
    "jaipur": 2, "coimbatore": 1
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    hour = df["hour"]

    # ── Time features ─────────────────────────────────────────────────────────
    df["is_night"]    = ((hour >= 22) | (hour <= 5)).astype(int)
    df["is_evening"]  = ((hour >= 18) & (hour <= 21)).astype(int)
    df["is_rush"]     = (((hour >= 7) & (hour <= 9)) | ((hour >= 17) & (hour <= 19))).astype(int)

    def hour_bucket(h):
        if h >= 22 or h <= 5:  return 0   # night
        if 6  <= h <= 9:        return 1   # morning rush
        if 10 <= h <= 16:       return 2   # daytime
        if 17 <= h <= 21:       return 3   # evening rush
        return 2
    df["hour_bucket"] = hour.apply(hour_bucket)

    # ── Weather features ──────────────────────────────────────────────────────
    w = df["weather"]
    df["weather_enc"] = w.map(WEATHER_MAP).fillna(0).astype(int)
    df["is_rainy"]    = w.isin(["rain", "rainy", "snowy", "snow"]).astype(int)
    df["is_foggy"]    = w.isin(["fog", "foggy"]).astype(int)
    df["is_bad_weather"] = (df["weather_enc"] >= 2).astype(int)

    # ── Road features ─────────────────────────────────────────────────────────
    df["road_enc"] = df["road_type"].map(ROAD_MAP).fillna(1).astype(int)
    df["is_highway"] = (df["road_type"] == "highway").astype(int)

    # ── Traffic density (new column) ──────────────────────────────────────────
    if "traffic_density" in df.columns:
        df["density_enc"] = df["traffic_density"].map(DENSITY_MAP).fillna(1).astype(int)
    else:
        df["density_enc"] = 1  # default medium

    # ── Visibility (new column) ───────────────────────────────────────────────
    if "visibility" in df.columns:
        df["visibility_enc"] = df["visibility"].map(VISIBILITY_MAP).fillna(1).astype(int)
        df["is_low_visibility"] = (df["visibility"] == "low").astype(int)
    else:
        df["visibility_enc"]    = 1
        df["is_low_visibility"] = 0

    # ── Speed limit (new column) ──────────────────────────────────────────────
    if "speed_limit" in df.columns:
        df["speed_limit_norm"] = (df["speed_limit"] / 100.0).round(2)
        df["is_high_speed"]    = (df["speed_limit"] >= 80).astype(int)
    else:
        df["speed_limit_norm"] = 0.5
        df["is_high_speed"]    = 0

    # ── Vehicle count (new column) ────────────────────────────────────────────
    if "vehicle_count" in df.columns:
        df["vehicle_count_norm"] = (df["vehicle_count"] / 200.0).round(4)
        df["is_crowded"]         = (df["vehicle_count"] > 100).astype(int)
    else:
        df["vehicle_count_norm"] = 0.3
        df["is_crowded"]         = 0

    # ── Day of week (new column) ──────────────────────────────────────────────
    if "day_of_week" in df.columns:
        df["day_enc"]      = df["day_of_week"].str[:3].map(DAY_MAP).fillna(0).astype(int)
        df["is_weekend"]   = df["day_of_week"].str[:3].isin(["sat", "sun"]).astype(int)
    else:
        df["day_enc"]    = 0
        df["is_weekend"] = 0

    # ── City risk index (new column) ──────────────────────────────────────────
    if "city" in df.columns:
        df["city_risk"] = df["city"].map(CITY_RISK_MAP).fillna(2).astype(int)
    else:
        df["city_risk"] = 2

    # ── Composite interaction features ────────────────────────────────────────
    # night + bad weather → very high risk combo
    df["night_bad_weather"]    = df["is_night"] * df["is_bad_weather"]
    # highway + high speed → risk amplifier
    df["highway_high_speed"]   = df["is_highway"] * df["is_high_speed"]
    # fog/rain + low visibility → compound hazard
    df["weather_vis_hazard"]   = df["is_bad_weather"] * df["is_low_visibility"]
    # high traffic + night → congestion at night
    df["night_crowded"]        = df["is_night"] * df["is_crowded"]

    return df


# ── Feature columns used for training ─────────────────────────────────────────
FEATURE_COLS = [
    # Base
    "latitude", "longitude", "hour",
    # Time
    "is_night", "is_evening", "is_rush", "hour_bucket", "day_enc", "is_weekend",
    # Weather
    "weather_enc", "is_rainy", "is_foggy", "is_bad_weather",
    # Road
    "road_enc", "is_highway",
    # Traffic / conditions
    "density_enc", "visibility_enc", "is_low_visibility",
    "speed_limit_norm", "is_high_speed",
    "vehicle_count_norm", "is_crowded",
    # City
    "city_risk",
    # Interactions
    "night_bad_weather", "highway_high_speed", "weather_vis_hazard", "night_crowded",
]


# ─── 4. Train / Test Split ────────────────────────────────────────────────────
def split_data(df: pd.DataFrame, label_enc: LabelEncoder):
    X = df[FEATURE_COLS].values
    y = label_enc.fit_transform(df["risk_level"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[Split] Train={len(X_train):,}  Test={len(X_test):,}")
    print(f"[Split] Classes: {list(label_enc.classes_)}")
    return X_train, X_test, y_train, y_test


# ─── 5. Model Training ────────────────────────────────────────────────────────
def train_model(X_train, y_train, n_classes: int) -> xgb.XGBClassifier:
    """
    Train XGBoost with:
    - sample_weight to handle class imbalance (no bias toward majority 'low' class)
    - deeper trees + more estimators for the richer feature set
    - min_child_weight tuned to avoid overfitting on minority classes
    """

    # Compute per-sample weights to counter class imbalance
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    model = xgb.XGBClassifier(
        n_estimators      = 500,
        max_depth         = 7,
        learning_rate     = 0.05,
        subsample         = 0.85,
        colsample_bytree  = 0.85,
        min_child_weight  = 3,
        gamma             = 0.1,
        reg_alpha         = 0.1,    # L1 regularisation
        reg_lambda        = 1.5,    # L2 regularisation
        use_label_encoder = False,
        eval_metric       = "mlogloss",
        num_class         = n_classes,
        random_state      = 42,
        n_jobs            = -1,
        tree_method       = "hist",  # faster on CPU
    )

    print("[Train] Fitting XGBoost with balanced class weights …")
    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        verbose=False
    )
    print("[Train] Done.")
    return model


# ─── 6. Evaluation ────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, label_enc: LabelEncoder):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test,   y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test,       y_pred, average="weighted", zero_division=0)
    mac_f1 = f1_score(y_test,     y_pred, average="macro",    zero_division=0)

    print("\n" + "═"*55)
    print("  MODEL EVALUATION")
    print("═"*55)
    print(f"  Accuracy         : {acc:.4f}")
    print(f"  Precision (wtd)  : {prec:.4f}")
    print(f"  Recall (wtd)     : {rec:.4f}")
    print(f"  F1 (weighted)    : {f1:.4f}")
    print(f"  F1 (macro)       : {mac_f1:.4f}  ← key metric for balance")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_enc.classes_))

    print("Confusion Matrix (rows=actual, cols=predicted):")
    cm    = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=label_enc.classes_, columns=label_enc.classes_)
    print(cm_df.to_string())
    print("═"*55)

    # Feature importance
    importances = model.feature_importances_
    feat_imp    = pd.Series(importances, index=FEATURE_COLS).sort_values(ascending=False)
    print("\nTop 10 Feature Importances:")
    print(feat_imp.head(10).to_string())
    print("═"*55 + "\n")

    return acc, mac_f1


# ─── 7. Save ──────────────────────────────────────────────────────────────────
def save_artifacts(model, label_enc, feature_cols):
    joblib.dump(model,        MODEL_PATH,    compress=3)
    joblib.dump(label_enc,    ENCODER_PATH,  compress=3)
    joblib.dump(feature_cols, FEATURES_PATH, compress=3)
    print(f"[Save] Model    → {MODEL_PATH}")
    print(f"[Save] Encoder  → {ENCODER_PATH}")
    print(f"[Save] Features → {FEATURES_PATH}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "═"*55)
    print("  AI ROAD ACCIDENT RISK PREDICTOR — TRAINING (v2)")
    print("═"*55 + "\n")

    df        = load_data(DATA_PATH)
    df        = preprocess(df)
    df        = engineer_features(df)

    label_enc = LabelEncoder()
    X_train, X_test, y_train, y_test = split_data(df, label_enc)

    model = train_model(X_train, y_train, n_classes=len(label_enc.classes_))
    acc, mac_f1 = evaluate(model, X_test, y_test, label_enc)
    save_artifacts(model, label_enc, FEATURE_COLS)

    print(f"✅  Training complete.  Accuracy={acc:.4f}  Macro-F1={mac_f1:.4f}\n")


if __name__ == "__main__":
    main()