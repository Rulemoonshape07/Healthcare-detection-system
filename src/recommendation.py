"""
recommendation.py
-------------------
Generates personalized health recommendations and status messages
based on the final predicted risk level.
"""

RECOMMENDATIONS = {
    "Safe": {
        "emoji": "😊",
        "title": "HEALTH STATUS: SAFE",
        "message_type": "success",
        "summary": "💚 Keep maintaining a healthy lifestyle.",
        "tips": [
            "🏃 Continue regular exercise.",
            "🥗 Eat a balanced diet.",
            "💧 Stay hydrated.",
            "😴 Get enough sleep.",
        ],
    },
    "Medium": {
        "emoji": "😐",
        "title": "HEALTH STATUS: MEDIUM RISK",
        "message_type": "warning",
        "summary": "⚠️ Some health indicators need attention.",
        "tips": [
            "🏃 Increase physical activity.",
            "🥗 Improve dietary habits.",
            "💧 Drink more water.",
            "🩺 Schedule routine health checkups.",
        ],
    },
    "High": {
        "emoji": "😟",
        "title": "HEALTH STATUS: HIGH RISK",
        "message_type": "error",
        "summary": "❌ High Blood Pressure / Blood Sugar / Cholesterol indicators detected.",
        "tips": [
            "🏥 Consult a healthcare professional.",
            "🥗 Follow a healthy diet plan.",
            "🚶 Exercise regularly.",
            "📅 Monitor health frequently.",
        ],
    },
    "Critical": {
        "emoji": "😨",
        "title": "HEALTH STATUS: CRITICAL",
        "message_type": "error",
        "summary": "🚨 Multiple health indicators are at dangerous levels.",
        "tips": [
            "🏥 Immediate medical consultation recommended.",
            "🚑 Seek professional medical advice.",
            "📋 Follow prescribed treatment plans.",
        ],
    },
}


def get_recommendation(risk_level: str) -> dict:
    """Return the recommendation dictionary for a given risk level."""
    return RECOMMENDATIONS.get(risk_level, RECOMMENDATIONS["Medium"])


if __name__ == "__main__":
    rec = get_recommendation("High")
    print(rec["title"])
    for tip in rec["tips"]:
        print(tip)
