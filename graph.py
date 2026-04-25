"""
agents/graph.py — LangGraph multi-agent workflow for Road Accident Risk Predictor.

Agent Pipeline:
  Input → DataAgent → FeatureAgent → PredictionAgent → DecisionAgent
        → ExplanationAgent → (if High) RecommendationAgent → Output

Each agent is a pure function that transforms a shared TypedDict state.
The graph is compiled once and reused across requests.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import TypedDict, Optional, Dict, Any, List
from langgraph.graph import StateGraph, END

from src.predict import pipeline, AccidentInput

# ─── Shared state schema ──────────────────────────────────────────────────────
class AgentState(TypedDict):
    # Raw input (user-provided)
    raw_input:       Dict[str, Any]

    # After DataAgent
    validated_input: Optional[Dict[str, Any]]
    data_errors:     List[str]

    # After FeatureAgent
    engineered_features: Optional[Dict[str, Any]]

    # After PredictionAgent
    risk_level:      Optional[str]   # low | medium | high  (lowercase, from LabelEncoder)
    probability:     Optional[float]
    probabilities:   Optional[Dict[str, float]]

    # After DecisionAgent
    decision_flags:  Optional[Dict[str, Any]]

    # After ExplanationAgent
    explanation:     Optional[str]

    # After RecommendationAgent
    recommendation:  Optional[str]

    # Final output (assembled by ExplanationAgent or last node)
    final_output:    Optional[Dict[str, Any]]


# ─── Valid option sets ─────────────────────────────────────────────────────────
VALID_WEATHER   = {"clear", "rainy", "foggy", "snowy", "windy"}
VALID_ROAD_TYPE = {"highway", "urban", "rural", "residential", "intersection"}


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 1 — DataAgent
# Validates and cleans raw user input.
# ══════════════════════════════════════════════════════════════════════════════
def data_agent(state: AgentState) -> AgentState:
    """
    Validates and normalises raw input. Collects errors rather than raising
    exceptions so the pipeline can return meaningful feedback to the user.
    """
    raw    = state["raw_input"]
    errors: List[str] = []
    cleaned: Dict[str, Any] = {}

    # latitude
    try:
        lat = float(raw.get("latitude", 0))
        if not (-90 <= lat <= 90):
            errors.append(f"latitude {lat} out of range (-90 to 90)")
        cleaned["latitude"] = lat
    except (TypeError, ValueError):
        errors.append("latitude must be a number")
        cleaned["latitude"] = 0.0

    # longitude
    try:
        lon = float(raw.get("longitude", 0))
        if not (-180 <= lon <= 180):
            errors.append(f"longitude {lon} out of range (-180 to 180)")
        cleaned["longitude"] = lon
    except (TypeError, ValueError):
        errors.append("longitude must be a number")
        cleaned["longitude"] = 0.0

    # hour
    try:
        hour = int(raw.get("hour", 12))
        if not (0 <= hour <= 23):
            errors.append(f"hour {hour} out of range (0-23)")
            hour = max(0, min(23, hour))
        cleaned["hour"] = hour
    except (TypeError, ValueError):
        errors.append("hour must be an integer 0-23")
        cleaned["hour"] = 12

    # weather
    weather = str(raw.get("weather", "clear")).lower().strip()
    if weather not in VALID_WEATHER:
        errors.append(f"weather '{weather}' invalid. Choose from: {VALID_WEATHER}")
        weather = "clear"
    cleaned["weather"] = weather

    # road_type
    road_type = str(raw.get("road_type", "urban")).lower().strip()
    if road_type not in VALID_ROAD_TYPE:
        errors.append(f"road_type '{road_type}' invalid. Choose from: {VALID_ROAD_TYPE}")
        road_type = "urban"
    cleaned["road_type"] = road_type

    return {
        **state,
        "validated_input": cleaned,
        "data_errors":     errors,
    }


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 2 — FeatureAgent
# Applies domain feature engineering (mirrors src/train.py logic).
# ══════════════════════════════════════════════════════════════════════════════
def feature_agent(state: AgentState) -> AgentState:
    """
    Computes derived features from validated input and annotates them
    with human-readable descriptions for the explanation layer.
    """
    inp  = state["validated_input"]
    hour = inp["hour"]
    w    = inp["weather"]

    def hour_bucket(h: int) -> int:
        if h >= 22 or h <= 5:  return 0   # night
        if 6 <= h <= 9:         return 1   # morning rush
        if 10 <= h <= 16:       return 2   # daytime
        return 3                            # evening rush

    bucket_label = {0: "night (22-05)", 1: "morning rush (06-09)",
                    2: "daytime (10-16)", 3: "evening rush (17-21)"}
    bucket       = hour_bucket(hour)

    WEATHER_MAP = {"clear":0,"windy":1,"rainy":2,"foggy":3,"snowy":4}
    ROAD_MAP    = {"residential":0,"urban":1,"intersection":2,"rural":3,"highway":4}

    features = {
        "latitude":    inp["latitude"],
        "longitude":   inp["longitude"],
        "hour":        hour,
        "is_night":    int(hour >= 22 or hour <= 5),
        "is_rainy":    int(w in ("rainy", "snowy")),
        "is_foggy":    int(w == "foggy"),
        "hour_bucket": bucket,
        "weather_enc": WEATHER_MAP.get(w, 0),
        "road_enc":    ROAD_MAP.get(inp["road_type"], 1),
        # Human-readable annotations (not fed to model, used by ExplanationAgent)
        "_hour_label":   f"{hour:02d}:00",
        "_period_label": bucket_label[bucket],
        "_weather":      w,
        "_road_type":    inp["road_type"],
        "_lat":          inp["latitude"],
        "_lon":          inp["longitude"],
    }

    return {**state, "engineered_features": features}


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 3 — PredictionAgent
# Calls the XGBoost model via the prediction pipeline.
# ══════════════════════════════════════════════════════════════════════════════
def prediction_agent(state: AgentState) -> AgentState:
    """Invokes XGBoost classifier and stores raw prediction results."""
    inp = state["validated_input"]

    accident_input = AccidentInput(
        latitude  = inp["latitude"],
        longitude = inp["longitude"],
        hour      = inp["hour"],
        weather   = inp["weather"],
        road_type = inp["road_type"],
    )

    result = pipeline.predict(accident_input)

    # Normalise risk_level to lowercase so all downstream agents
    # use a single consistent casing: "high" | "medium" | "low"
    return {
        **state,
        "risk_level":    result.risk_level.lower(),   # ✅ FIX: normalise here once
        "probability":   result.probability,
        "probabilities": result.probabilities,
    }


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 4 — DecisionAgent
# Applies business logic thresholds and flags critical conditions.
# ══════════════════════════════════════════════════════════════════════════════
def decision_agent(state: AgentState) -> AgentState:
    """
    Evaluates risk level + contributing factor flags.
    Sets decision_flags used by downstream agents.
    """
    risk = state["risk_level"]   # guaranteed lowercase: "high" | "medium" | "low"
    prob = state["probability"]
    feat = state["engineered_features"]

    flags = {
        # ✅ FIX: compare against lowercase strings (was "High", "Medium")
        "is_high_risk":         risk == "high",
        "is_medium_risk":       risk == "medium",
        "is_night_driving":     feat["is_night"] == 1,
        "is_adverse_weather":   feat["weather_enc"] >= 2,   # rainy/foggy/snowy
        "is_dangerous_road":    feat["road_enc"] >= 3,       # rural/highway
        "is_rush_hour":         feat["hour_bucket"] in (1, 3),
        "confidence_high":      prob >= 0.70,
        "confidence_medium":    0.50 <= prob < 0.70,
        # ✅ FIX: was risk == "High" — never True because risk is lowercase
        "needs_recommendation": risk == "high" or prob >= 0.65,
    }

    return {**state, "decision_flags": flags}


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 5 — ExplanationAgent
# Generates human-readable explanation of the predicted risk.
# ══════════════════════════════════════════════════════════════════════════════
# ✅ FIX: keys are now lowercase to match normalised risk_level
_RISK_COLOR = {"high": "🔴", "medium": "🟡", "low": "🟢"}

def explanation_agent(state: AgentState) -> AgentState:
    """
    Builds a specific, data-driven explanation sentence without vague generalities.
    Uses feature annotations and decision flags to cite exact causes.
    """
    risk  = state["risk_level"]   # "high" | "medium" | "low"
    prob  = state["probability"]
    feat  = state["engineered_features"]
    flags = state["decision_flags"]

    causes: List[str] = []

    # Time-based causes
    if flags["is_night_driving"]:
        causes.append("it is nighttime (reduced visibility and driver fatigue)")
    elif flags["is_rush_hour"]:
        period = feat["_period_label"]
        causes.append(f"it is {period} (high traffic volume increases collision probability)")

    # Weather causes
    w = feat["_weather"]
    if w == "rainy":
        causes.append("rain reduces tyre grip and braking distance by up to 40%")
    elif w == "snowy":
        causes.append("snow severely reduces traction and visibility")
    elif w == "foggy":
        causes.append("fog limits visibility to dangerous levels")
    elif w == "windy":
        causes.append("strong winds increase lateral vehicle instability")

    # Road type causes
    road = feat["_road_type"]
    if road == "highway":
        causes.append("highway driving involves high speeds where crashes are more severe")
    elif road == "rural":
        causes.append("rural roads are narrower with limited lighting and emergency access")
    elif road == "intersection":
        causes.append("intersections are high-collision zones due to crossing traffic flows")

    # Confidence note
    confidence_str = f"Model confidence: {prob:.1%}."

    # Compose explanation
    risk_icon = _RISK_COLOR.get(risk, "⚪")
    if causes:
        cause_str = "; ".join(causes)
        # ✅ FIX: compare against lowercase (was "High", "Medium")
        if risk == "high":
            explanation = (
                f"{risk_icon} HIGH RISK — The predicted accident risk is HIGH because {cause_str}. "
                f"{confidence_str}"
            )
        elif risk == "medium":
            explanation = (
                f"{risk_icon} MEDIUM RISK — The risk is moderate because {cause_str}. "
                f"Conditions are manageable but require attention. {confidence_str}"
            )
        else:
            explanation = (
                f"{risk_icon} LOW RISK — Conditions are relatively safe: "
                f"{cause_str or 'favourable weather, good visibility, and standard road type'}. "
                f"{confidence_str}"
            )
    else:
        explanation = (
            f"{risk_icon} {risk.upper()} RISK — No single dominant risk factor identified. "
            f"Overall conditions at {feat['_hour_label']} on {road} road with {w} weather. "
            f"{confidence_str}"
        )

    return {**state, "explanation": explanation}


# ══════════════════════════════════════════════════════════════════════════════
# AGENT 6 — RecommendationAgent
# Provides actionable safety recommendations for High/elevated risk scenarios.
# ══════════════════════════════════════════════════════════════════════════════
def recommendation_agent(state: AgentState) -> AgentState:
    """
    Generates contextual, specific recommendations based on the risk factors.
    Only triggered when risk is high or model confidence is >= 0.65.
    """
    flags = state["decision_flags"]
    feat  = state["engineered_features"]
    risk  = state["risk_level"]   # "high" | "medium" | "low"
    recs:  List[str] = []

    # Night driving recommendations
    if flags["is_night_driving"]:
        recs.append("Ensure headlights are fully operational and use high beams on unlit roads")
        recs.append("Increase following distance to at least 4 seconds — fatigue impairs reaction time at night")

    # Weather recommendations
    w = feat["_weather"]
    if w == "rainy":
        recs.append("Reduce speed by 30% and switch on headlights — wet roads triple stopping distance")
        recs.append("Avoid sudden braking or sharp steering inputs on wet surfaces")
    elif w == "snowy":
        recs.append("Drive at 50% of normal speed and avoid overtaking — snow chains recommended")
        recs.append("Keep a 10-second following distance and brake very gently")
    elif w == "foggy":
        recs.append("Use fog lights (NOT high beams) and drive below 40 km/h in dense fog")
        recs.append("If visibility drops below 50 m, pull off the road safely and wait")
    elif w == "windy":
        recs.append("Grip the steering wheel firmly; be alert to sudden gusts on bridges and open roads")

    # Road type recommendations
    road = feat["_road_type"]
    if road == "highway":
        recs.append("Maintain lane discipline and signal well in advance — highway crashes are high-speed and severe")
        recs.append("Avoid drowsy driving; take mandatory 15-min breaks every 2 hours on long highway stretches")
    elif road == "rural":
        recs.append("Watch for pedestrians, cyclists, and animals on rural roads — they appear without warning")
        recs.append("Inform someone of your route — emergency response times are longer in rural areas")
    elif road == "intersection":
        recs.append("Approach intersections at reduced speed and look both ways even on green lights")
        recs.append("Be extra cautious of red-light runners and turning trucks")

    # Rush hour
    if flags["is_rush_hour"]:
        recs.append("During rush hour, increase following distance and anticipate sudden stops")

    # Always-applicable high risk advice
    # ✅ FIX: was risk == "High" — never matched because risk is lowercase
    if risk == "high":
        recs.append("Consider delaying travel until conditions improve if the journey is non-essential")
        recs.append("Ensure your emergency contact knows your departure time and expected arrival")

    # Fallback if no specific recs generated
    if not recs:
        recs = [
            "Stay alert and avoid distractions (phone, food) while driving",
            "Wear seatbelt and ensure all passengers are buckled",
        ]

    recommendation = "⚠️ SAFETY RECOMMENDATIONS:\n" + "\n".join(
        f"  {i+1}. {r}" for i, r in enumerate(recs)
    )

    return {**state, "recommendation": recommendation}


# ══════════════════════════════════════════════════════════════════════════════
# ROUTING FUNCTION — decides whether RecommendationAgent is needed
# ══════════════════════════════════════════════════════════════════════════════
def route_after_decision(state: AgentState) -> str:
    """
    High risk or high-confidence elevated risk → RecommendationAgent.
    Otherwise → ExplanationAgent directly.
    """
    if state["decision_flags"]["needs_recommendation"]:
        return "recommendation_agent"
    return "explanation_agent"


# ══════════════════════════════════════════════════════════════════════════════
# GRAPH ASSEMBLY
# ══════════════════════════════════════════════════════════════════════════════
def build_graph() -> StateGraph:
    """Compile the LangGraph agent workflow. Call once at application startup."""

    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("data_agent",           data_agent)
    graph.add_node("feature_agent",        feature_agent)
    graph.add_node("prediction_agent",     prediction_agent)
    graph.add_node("decision_agent",       decision_agent)
    graph.add_node("explanation_agent",    explanation_agent)
    graph.add_node("recommendation_agent", recommendation_agent)

    # Define edges
    graph.set_entry_point("data_agent")
    graph.add_edge("data_agent",       "feature_agent")
    graph.add_edge("feature_agent",    "prediction_agent")
    graph.add_edge("prediction_agent", "decision_agent")

    # Conditional routing after DecisionAgent
    graph.add_conditional_edges(
        "decision_agent",
        route_after_decision,
        {
            "recommendation_agent": "recommendation_agent",
            "explanation_agent":    "explanation_agent",
        }
    )

    # RecommendationAgent always flows into ExplanationAgent
    graph.add_edge("recommendation_agent", "explanation_agent")
    graph.add_edge("explanation_agent", END)

    return graph.compile()


# ─── Singleton compiled graph ─────────────────────────────────────────────────
accident_risk_graph = build_graph()


# ─── Public API ───────────────────────────────────────────────────────────────
def run_prediction_pipeline(
    latitude:  float,
    longitude: float,
    hour:      int,
    weather:   str,
    road_type: str,
) -> Dict[str, Any]:
    """
    Entry point for FastAPI and Streamlit.
    Returns a flat dict with: risk_level, probability, probabilities,
    explanation, recommendation, data_errors.
    """
    # Ensure model is loaded
    if pipeline._model is None:
        pipeline.load()

    initial_state: AgentState = {
        "raw_input": {
            "latitude":  latitude,
            "longitude": longitude,
            "hour":      hour,
            "weather":   weather,
            "road_type": road_type,
        },
        "validated_input":      None,
        "data_errors":          [],
        "engineered_features":  None,
        "risk_level":           None,
        "probability":          None,
        "probabilities":        None,
        "decision_flags":       None,
        "explanation":          None,
        "recommendation":       None,
        "final_output":         None,
    }

    final_state = accident_risk_graph.invoke(initial_state)

    return {
        "risk_level":     final_state["risk_level"],
        "probability":    final_state["probability"],
        "probabilities":  final_state["probabilities"],
        "explanation":    final_state["explanation"],
        "recommendation": final_state.get("recommendation", "No specific recommendations — maintain standard safe driving practices."),
        "data_errors":    final_state["data_errors"],
        "features_used":  final_state.get("engineered_features", {}),
    }


# ─── CLI test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = run_prediction_pipeline(
        latitude=28.61,
        longitude=77.20,
        hour=2,
        weather="foggy",
        road_type="highway",
    )
    print("\n" + "═"*60)
    print("  AGENT PIPELINE OUTPUT")
    print("═"*60)
    print(f"  Risk Level    : {result['risk_level']}")
    print(f"  Probability   : {result['probability']:.2%}")
    print(f"  Probabilities : {result['probabilities']}")
    print(f"\n  Explanation:\n  {result['explanation']}")
    print(f"\n  {result['recommendation']}")
    if result["data_errors"]:
        print(f"\n  ⚠ Data warnings: {result['data_errors']}")
    print("═"*60)