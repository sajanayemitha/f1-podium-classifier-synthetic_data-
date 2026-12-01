from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "f1_races.csv"
MODEL_PATH = ROOT / "models" / "podium_model.joblib"
REPORT_PATH = ROOT / "reports" / "metrics.txt"

NUMERIC = ["grid_position", "quali_gap_s", "team_strength", "driver_rating",
           "pit_stops", "driver_experience_yrs"]
CATEGORICAL = ["circuit_type", "weather", "start_tyre"]
TARGET = "podium"
RANDOM_STATE = 42
