"""Column names and synthetic (made-up) sample data."""
import numpy as np
import pandas as pd

SUBJECTS = ["Maths", "Physics", "Programming", "Electronics", "English"]
FEATURES = SUBJECTS + ["Attendance", "Assignment", "Internal", "Previous_Score"]
TARGET = "Final_Score"
COLUMNS = ["Student_ID", "Name"] + FEATURES + [TARGET]


def sample_data(n=80, seed=42):
    rng = np.random.default_rng(seed)
    ability = rng.normal(65, 12, n)
    attendance = np.clip(rng.normal(80, 10, n) + 0.25 * (ability - 65), 40, 100)

    def score(noise):
        return np.clip(ability + rng.normal(0, noise, n), 0, 100).round(1)

    df = pd.DataFrame({"Student_ID": [f"S{i:03d}" for i in range(1, n + 1)],
                       "Name": [f"Student {i}" for i in range(1, n + 1)]})
    for s in SUBJECTS:
        df[s] = score(8)
    df["Attendance"] = attendance.round(1)
    df["Assignment"] = score(7)
    df["Internal"] = score(6)
    df["Previous_Score"] = score(6)
    final = (0.35 * df[SUBJECTS].mean(axis=1) + 0.25 * df["Internal"]
             + 0.20 * df["Previous_Score"] + 0.10 * df["Assignment"]
             + 0.10 * df["Attendance"] + rng.normal(0, 3, n))
    df[TARGET] = final.clip(0, 100).round(1)
    df.loc[df.index[-10:], TARGET] = np.nan      # last 10: result not yet known
    return df[COLUMNS]
