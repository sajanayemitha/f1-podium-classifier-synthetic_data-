"""Predict podium chances for a few example drivers."""
import joblib
import pandas as pd
from config import MODEL_PATH

drivers = pd.DataFrame([
    dict(grid_position=1,  quali_gap_s=0.0, team_strength=0.95, driver_rating=0.95,
         pit_stops=2, driver_experience_yrs=12, circuit_type="permanent", weather="dry", start_tyre="soft"),
    dict(grid_position=8,  quali_gap_s=0.8, team_strength=0.55, driver_rating=0.65,
         pit_stops=2, driver_experience_yrs=6,  circuit_type="street", weather="wet", start_tyre="medium"),
    dict(grid_position=18, quali_gap_s=1.9, team_strength=0.15, driver_rating=0.40,
         pit_stops=3, driver_experience_yrs=1,  circuit_type="high_speed", weather="dry", start_tyre="hard"),
])

model = joblib.load(MODEL_PATH)
drivers["podium_probability"] = model.predict_proba(drivers)[:, 1].round(3)
drivers["prediction"] = model.predict(drivers.drop(columns="podium_probability")).astype(int)
print(drivers[["grid_position", "team_strength", "weather", "podium_probability", "prediction"]])

from config import ROOT

out_path = ROOT / "reports" / "predictions.csv"
drivers.to_csv(out_path, index=False)
print(f"Saved predictions to {out_path}")