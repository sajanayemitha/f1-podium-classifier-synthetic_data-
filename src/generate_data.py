"""Create a synthetic Formula 1 dataset: one row = one driver in one race."""
import numpy as np
import pandas as pd
from config import DATA_PATH, RANDOM_STATE


def generate(n=4000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)

    team_strength = rng.beta(2.5, 2.5, n)                    # 0 (backmarker) .. 1 (top team)
    driver_rating = np.clip(rng.normal(0.5 + 0.2 * (team_strength - 0.5), 0.2, n), 0, 1)
    experience = rng.integers(0, 18, n)

    # Better car + driver -> better grid slot (with noise)
    quali_score = 0.6 * team_strength + 0.4 * driver_rating + rng.normal(0, 0.12, n)
    grid = pd.Series(quali_score).rank(ascending=False, method="first").values
    grid = (np.ceil(grid / n * 20)).astype(int)              # 1..20
    quali_gap = np.round(np.clip((grid - 1) * 0.11 + rng.normal(0, 0.15, n), 0, None), 3)

    circuit = rng.choice(["street", "permanent", "high_speed"], n, p=[0.25, 0.5, 0.25])
    weather = rng.choice(["dry", "wet"], n, p=[0.85, 0.15])
    start_tyre = rng.choice(["soft", "medium", "hard"], n, p=[0.35, 0.45, 0.2])
    pit_stops = rng.choice([1, 2, 3], n, p=[0.45, 0.45, 0.1])

    # Hidden "true" rule that the model must learn
    z = (-0.38 * (grid - 1) + 3.0 * team_strength + 2.0 * driver_rating
         + 0.06 * experience - 0.7 * (pit_stops == 3)
         + 0.6 * ((weather == "wet") & (driver_rating > 0.6))
         + 0.3 * (circuit == "street") * (grid <= 5) - 1.2)
    p = 1 / (1 + np.exp(-z))
    podium = rng.binomial(1, p)

    return pd.DataFrame({
        "grid_position": grid, "quali_gap_s": quali_gap,
        "team_strength": team_strength.round(3), "driver_rating": driver_rating.round(3),
        "driver_experience_yrs": experience, "circuit_type": circuit,
        "weather": weather, "start_tyre": start_tyre, "pit_stops": pit_stops,
        "podium": podium,
    })


if __name__ == "__main__":
    df = generate()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows to {DATA_PATH}  (podium rate: {df.podium.mean():.1%})")
