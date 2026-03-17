import pandas as pd
import numpy as np
import pickle, json, warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor
import shap
warnings.filterwarnings("ignore")

df = pd.read_csv("riders_training.csv")

le_model    = LabelEncoder()
le_platform = LabelEncoder()
le_zone     = LabelEncoder()
le_pincode  = LabelEncoder()

df["delivery_model_enc"] = le_model.fit_transform(df["delivery_model"])
df["platform_enc"]       = le_platform.fit_transform(df["platform"])
df["zone_type_enc"]      = le_zone.fit_transform(df["zone_type"])
df["pincode_enc"]        = le_pincode.fit_transform(df["pincode"])

# city_tier REMOVED — pincode-level risk scores carry all location info
FEATURES = [
    "weekly_earnings", "deliveries_per_day", "is_part_time",
    "earnings_consistency", "experience_months", "multi_platform",
    "cold_chain",
    "flood_risk", "heat_risk", "aqi_risk", "cyclone_risk", "coastal_zone",
    "seasonal_index", "month",
    "no_claim_weeks", "no_claim_discount",
    "delivery_model_enc", "platform_enc", "zone_type_enc", "pincode_enc",
]

X        = df[FEATURES]
y_premium= df["weekly_premium"]
y_payout = df["max_weekly_payout"]

X_train,X_test,yp_train,yp_test,yo_train,yo_test = train_test_split(
    X, y_premium, y_payout, test_size=0.2, random_state=42)

premium_model = XGBRegressor(n_estimators=300,max_depth=6,learning_rate=0.05,
                              subsample=0.8,colsample_bytree=0.8,random_state=42,n_jobs=-1)
premium_model.fit(X_train, yp_train)
yp_pred = premium_model.predict(X_test)
print(f"=== PREMIUM MODEL ===")
print(f"MAE  : ₹{mean_absolute_error(yp_test, yp_pred):.2f}")
print(f"R²   : {r2_score(yp_test, yp_pred):.4f}")

payout_model = XGBRegressor(n_estimators=200,max_depth=5,learning_rate=0.05,random_state=42,n_jobs=-1)
payout_model.fit(X_train, yo_train)
yo_pred = payout_model.predict(X_test)
print(f"\n=== PAYOUT MODEL ===")
print(f"MAE  : ₹{mean_absolute_error(yo_test, yo_pred):.2f}")
print(f"R²   : {r2_score(yo_test, yo_pred):.4f}")

explainer  = shap.TreeExplainer(premium_model)
shap_vals  = explainer.shap_values(X_test[:500])
shap_imp   = pd.DataFrame({"feature":FEATURES,
                            "mean_shap":np.abs(shap_vals).mean(axis=0)
                           }).sort_values("mean_shap",ascending=False)
print("\n=== SHAP FEATURE IMPORTANCE ===")
print(shap_imp.to_string(index=False))

pickle.dump(premium_model, open("premium_model.pkl","wb"))
pickle.dump(payout_model,  open("payout_model.pkl","wb"))
pickle.dump(explainer,     open("shap_explainer.pkl","wb"))

encoders = {
    "delivery_model": [str(x) for x in le_model.classes_],
    "platform":       [str(x) for x in le_platform.classes_],
    "zone_type":      [str(x) for x in le_zone.classes_],
    "pincode":        [str(x) for x in le_pincode.classes_],
    "features":       FEATURES,
}

with open("encoders.json","w") as f:
    json.dump(encoders, f, indent=2)

print("\n✅ Models + encoders saved.")
