from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import pickle, json, numpy as np

app = FastAPI(title="Kavaach ML Service", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

try:
    premium_model = pickle.load(open("premium_model.pkl","rb"))
    payout_model  = pickle.load(open("payout_model.pkl","rb"))
    explainer     = pickle.load(open("shap_explainer.pkl","rb"))
    with open("encoders.json") as f:         encoders    = json.load(f)
    with open("pincode_risk_map.json") as f: PINCODE_MAP = json.load(f)
    print("✅ Models + pincode map loaded")
except Exception as e:
    print(f"⚠️  {e} — run generate_data.py then train_model.py first")
    premium_model = payout_model = explainer = encoders = PINCODE_MAP = None


class RiderProfile(BaseModel):
    pincode:              str   = Field(...)
    weekly_earnings:      int   = Field(..., ge=1500, le=15000)
    deliveries_per_day:   int   = Field(..., ge=1,    le=30)
    delivery_model:       str   = Field(...)
    platform:             str   = Field(...)
    zone_type:            str   = Field(...)
    cold_chain:           int   = Field(..., ge=0, le=1)
    seasonal_index:       float = Field(..., ge=0, le=1)
    month:                int   = Field(..., ge=1, le=12)
    experience_months:    int   = Field(default=6)
    earnings_consistency: float = Field(default=0.70)
    multi_platform:       int   = Field(default=0)
    no_claim_weeks:       int   = Field(default=0)
    no_claim_discount:    float = Field(default=0.0)
    is_part_time:         Optional[int] = None


LABEL_MAP = {
    "weekly_earnings":      "Your weekly earnings",
    "delivery_model_enc":   "Your delivery type",
    "flood_risk":           "Flood risk in your area",
    "heat_risk":            "Heat risk in your area",
    "aqi_risk":             "Air quality risk",
    "cyclone_risk":         "Cyclone risk",
    "seasonal_index":       "Current season risk",
    "cold_chain":           "Cold-chain deliveries",
    "coastal_zone":         "Coastal location",
    "zone_type_enc":        "Your delivery zone",
    "no_claim_discount":    "No-claim discount",
    "no_claim_weeks":       "No-claim streak (weeks)",
    "experience_months":    "Your experience",
    "earnings_consistency": "Earnings stability",
    "pincode_enc":          "Your area (pincode)",
}


@app.get("/")
def health():
    return {
        "message":         "Kavaach ML Service v2 ✅",
        "status":          "ready" if premium_model else "models_not_loaded",
        "pincodes_loaded": len(PINCODE_MAP) if PINCODE_MAP else 0
    }


@app.get("/pincode/{pincode}")
def get_pincode_risk(pincode: str):
    if PINCODE_MAP is None:
        raise HTTPException(503, "Service not ready")
    if pincode not in PINCODE_MAP:
        raise HTTPException(404, f"Pincode {pincode} not in risk map.")
    return {"pincode": pincode, **PINCODE_MAP[pincode]}


@app.post("/premium/calculate")
def calculate_premium(rider: RiderProfile):
    if premium_model is None:
        raise HTTPException(503, "Models not loaded. Run generate_data.py then train_model.py.")

    if rider.pincode not in PINCODE_MAP:
        raise HTTPException(404, f"Pincode {rider.pincode} not found.")
    risk = PINCODE_MAP[rider.pincode]

    def safe_enc(classes, val, fallback=0):
        return classes.index(val) if val in classes else fallback

    is_part_time = rider.is_part_time if rider.is_part_time is not None                    else (1 if rider.deliveries_per_day < 5 else 0)

    features = [
        rider.weekly_earnings,
        rider.deliveries_per_day,
        is_part_time,
        rider.earnings_consistency,
        rider.experience_months,
        rider.multi_platform,
        rider.cold_chain,
        risk["flood_risk"],
        risk["heat_risk"],
        risk["aqi_risk"],
        risk["cyclone_risk"],
        risk["coastal_zone"],
        rider.seasonal_index,
        rider.month,
        rider.no_claim_weeks,
        rider.no_claim_discount,
        safe_enc(encoders["delivery_model"], rider.delivery_model),
        safe_enc(encoders["platform"],       rider.platform),
        safe_enc(encoders["zone_type"],      rider.zone_type),
        safe_enc(encoders["pincode"],        rider.pincode),
    ]

    fv = np.array([features])

    # ── PREMIUM: ML predicts true risk price, then 3-layer cap applied ───────
    raw_premium       = float(premium_model.predict(fv)[0])
    affordability_cap = rider.weekly_earnings * 0.04   # 4% of weekly earnings
    absolute_cap      = 300                             # hard ceiling ₹300/week
    premium           = min(raw_premium, affordability_cap, absolute_cap)
    premium           = max(25, round(premium, 2))      # floor ₹25

    # ── PAYOUT: proportional to earnings, no ceiling, only floor ₹200 ────────
    raw_payout = float(payout_model.predict(fv)[0])
    max_payout = int(max(200, round(raw_payout, 0)))

    # ── SHAP explanation ──────────────────────────────────────────────────────
    shap_vals = explainer.shap_values(fv)[0]
    breakdown = sorted(
        [{"feature": encoders["features"][i], "impact": round(float(shap_vals[i]), 2)}
         for i in range(len(encoders["features"]))],
        key=lambda x: abs(x["impact"]), reverse=True
    )[:8]

    shap_display = [
        {
            "label":     LABEL_MAP.get(b["feature"], b["feature"]),
            "impact":    b["impact"],
            "direction": "increases" if b["impact"] > 0 else "decreases"
        }
        for b in breakdown
    ]

    # ── Was premium capped? Tell the frontend ────────────────────────────────
    was_capped      = raw_premium > premium
    cap_reason      = None
    if was_capped:
        if affordability_cap <= absolute_cap and raw_premium > affordability_cap:
            cap_reason = f"Capped at 4% of your weekly earnings (₹{int(affordability_cap)})"
        else:
            cap_reason = "Capped at ₹300 absolute maximum"

    tier = "basic" if premium < 50 else ("standard" if premium < 100 else "premium")

    return {
        "pincode":           rider.pincode,
        "city":              risk["city"],
        "weekly_premium":    premium,
        "raw_ml_premium":    round(raw_premium, 2),   # what ML actually calculated
        "was_capped":        was_capped,
        "cap_reason":        cap_reason,
        "max_weekly_payout": max_payout,
        "tier":              tier,
        "pincode_risk": {
            "flood_risk":   risk["flood_risk"],
            "heat_risk":    risk["heat_risk"],
            "aqi_risk":     risk["aqi_risk"],
            "cyclone_risk": risk["cyclone_risk"],
            "coastal_zone": risk["coastal_zone"],
        },
        "shap_breakdown": shap_display,
        "summary": f"Personalized for pincode {rider.pincode} ({risk['city']})"
    }
