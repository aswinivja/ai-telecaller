"""Business-policy tables chosen for this solution.

Everything here is a design decision, not supplied data. Tables marked
ILLUSTRATIVE are stand-ins for what Marico's sales team would own in production
(scheme calendar, rep roster); the agent may quote only what is written here.
"""
from __future__ import annotations

import os
from datetime import date, datetime

# ---------------------------------------------------------------- when to call
DUE_THRESHOLD = 0.8            # call when days since last order >= 80% of the retailer's cycle
FESTIVAL_DUE_THRESHOLD = 0.5   # ...or >= 50% in the run-up to a festival in the retailer's state
FESTIVAL_LEAD_DAYS = 30        # how early before a festival the run-up starts

# ---------------------------------------------------------------- human handover
LARGE_ORDER_MULTIPLIER = 2.0   # order above 2x the shop's typical order value -> a rep double-checks it
MAX_MISUNDERSTANDINGS = 2      # after 2 failed attempts to understand, hand over to a human

# Languages the voice stack (Chrome speech in/out + LLM) handles reliably. Others go to a human rep.
AI_LANGUAGES = {"english", "hindi", "tamil", "telugu", "kannada", "malayalam", "marathi", "gujarati", "bengali"}

# ILLUSTRATIVE roster: which human team takes a call in each language.
LANGUAGE_REPS = {
    "odia": "Bhubaneswar tele-sales team (Odia)",
    "assamese": "Guwahati tele-sales team (Assamese)",
}
DEFAULT_REP_TEAM = "Regional tele-sales team"


def ai_supports(language: str) -> bool:
    return (language or "").strip().lower() in AI_LANGUAGES


def rep_team(language: str) -> str:
    return LANGUAGE_REPS.get((language or "").strip().lower(), f"{DEFAULT_REP_TEAM} ({language or 'Hindi'})")


# ---------------------------------------------------------------- same-brand add-ons
# What a shop that sells X is likely to sell next from the SAME brand (complementary, not a substitute).
COMPLEMENTS = {
    "P001": ["P016", "P004"], "P002": ["P016", "P005"], "P003": ["P016", "P004"],      # Parachute oil -> hair cream / Advansed
    "P004": ["P016", "P001"], "P005": ["P016", "P001"], "P016": ["P001", "P004"],
    "P006": ["P009", "P019"], "P007": ["P009", "P019"], "P008": ["P009", "P019"],      # Saffola oil -> oats / honey
    "P009": ["P011", "P019"], "P010": ["P011", "P020"], "P011": ["P009", "P019"],      # Saffola oats -> masala oats / honey
    "P019": ["P020", "P009"], "P020": ["P019", "P010"],
    "P012": ["P013"], "P013": ["P012"],                                                # Livon serum sizes
    "P014": ["P015"], "P015": ["P014"],                                                # Set Wet gel <-> deo
    "P017": ["P018"], "P018": ["P017"],                                                # Nihar sizes
}

# ---------------------------------------------------------------- festivals (ILLUSTRATIVE)
# Dates and offers are placeholders for Marico's trade-scheme calendar. The agent may mention ONLY these offers.
FESTIVALS = [
    {"name": "Christmas", "date": "2026-12-25",
     "states": {"Kerala", "Goa", "Tamil Nadu", "Karnataka", "West Bengal", "Assam", "Maharashtra"},
     "offer": "Illustrative Christmas scheme: 1 free Saffola Honey 500 g on Saffola orders above Rs 3,000",
     "brands": {"Saffola"}},
    {"name": "Pongal / Makar Sankranti", "date": "2027-01-14",
     "states": {"Tamil Nadu", "Andhra Pradesh", "Telangana", "Karnataka", "Gujarat", "Maharashtra", "Rajasthan",
                "Uttar Pradesh", "Bihar", "Madhya Pradesh"},
     "offer": "Illustrative Sankranti scheme: 1 free Parachute 200 ml with every 12 Parachute 500 ml",
     "brands": {"Parachute"}},
    {"name": "Magh Bihu", "date": "2027-01-15", "states": {"Assam"},
     "offer": "Illustrative Bihu scheme: 1 free Parachute 200 ml with every 12 Parachute 500 ml",
     "brands": {"Parachute"}},
    {"name": "Holi", "date": "2027-03-22",
     "states": {"Uttar Pradesh", "Bihar", "Delhi", "Rajasthan", "Madhya Pradesh", "Haryana", "Punjab", "Gujarat"},
     "offer": "Illustrative Holi scheme: 1 free Livon Serum 50 ml with every 6 Livon Serum 100 ml",
     "brands": {"Livon"}},
]


def today() -> date:
    """Business date; set BUSINESS_DATE=YYYY-MM-DD to demo a different day."""
    v = os.getenv("BUSINESS_DATE")
    return datetime.strptime(v, "%Y-%m-%d").date() if v else date.today()


def active_festival(state: str, on: date | None = None) -> dict | None:
    on = on or today()
    for f in FESTIVALS:
        d = datetime.strptime(f["date"], "%Y-%m-%d").date()
        if state in f["states"] and 0 <= (d - on).days <= FESTIVAL_LEAD_DAYS:
            return {**f, "days_to_go": (d - on).days}
    return None


def is_wholesale(outlet_type: str) -> bool:
    return "wholesale" in (outlet_type or "").lower()
