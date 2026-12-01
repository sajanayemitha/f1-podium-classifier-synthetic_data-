"""Predict podium chances for drivers and save the results."""
import joblib
import pandas as pd
from config import MODEL_PATH, ROOT


def predict_driver(grid_position, quali_gap_s, team_strength, driver_rating,
                   pit_stops=2, driver_experience_yrs=5,
                   circuit_type="permanent", weather="dry", start_tyre="medium"):
    """Return (probability, label) for one driver finishing on the podium."""
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame([dict(
        grid_position=grid_position, quali_gap_s=quali_gap_s,
        team_strength=team_strength, driver_rating=driver_rating,
        pit_stops=pit_stops, driver_experience_yrs=driver_experience_yrs,
        circuit_type=circuit_type, weather=weather, start_tyre=start_tyre,
    )])
    prob = float(model.predict_proba(row)[0, 1])
    label = "PODIUM" if prob >= 0.5 else "NO PODIUM"
    return round(prob, 3), label


def predict_many(drivers, save_path=None):
    """Score a dict of {name: params}, optionally saving the results to CSV.

    Returns a DataFrame with one row per driver.
    """
    results = []
    for name, params in drivers.items():
        prob, label = predict_driver(**params)
        results.append({"driver": name, "podium_probability": prob,
                        "prediction": label, **params})
    df = pd.DataFrame(results)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    examples = {
        "Pole sitter, top team": dict(grid_position=1, quali_gap_s=0.0,
                                      team_strength=0.95, driver_rating=0.95,
                                      driver_experience_yrs=12, start_tyre="soft"),
        "Midfield in the wet": dict(grid_position=8, quali_gap_s=0.8,
                                    team_strength=0.55, driver_rating=0.65,
                                    driver_experience_yrs=6, circuit_type="street",
                                    weather="wet"),
        "Backmarker": dict(grid_position=18, quali_gap_s=1.9,
                           team_strength=0.15, driver_rating=0.40,
                           pit_stops=3, driver_experience_yrs=1,
                           circuit_type="high_speed", start_tyre="hard"),
    }

    out_path = ROOT / "reports" / "predictions.csv"
    results = predict_many(examples, save_path=out_path)

    for _, r in results.iterrows():
        print(f"{r['driver']:<24} {r['podium_probability']:>6.1%}  {r['prediction']}")
    print(f"\nSaved predictions to {out_path}")