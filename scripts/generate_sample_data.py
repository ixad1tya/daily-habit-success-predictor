from __future__ import annotations

import csv
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
HIST_PATH = DATA_DIR / "habit_data.csv"


def logistic(z: float) -> float:
    return 1 / (1 + math.exp(-z))


def build_dataset(n_rows: int = 160, seed: int = 42) -> None:
    random.seed(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for _ in range(n_rows):
        sleep = round(random.uniform(4.5, 9.5), 1)
        mood = random.randint(1, 5)
        energy = random.randint(1, 5)
        streak = random.randint(0, 30)
        prev_success = random.randint(0, 1)

        z = (
            -3.0
            + 0.55 * (sleep - 6.5)
            + 0.75 * (mood - 3)
            + 0.65 * (energy - 3)
            + 0.10 * streak
            + 0.9 * prev_success
            + random.gauss(0, 0.65)
        )
        success = 1 if random.random() < logistic(z) else 0
        rows.append([sleep, mood, energy, streak, prev_success, success])

    with HIST_PATH.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sleep_hours", "mood", "energy", "streak", "prev_success", "today_success"]
        )
        writer.writerows(rows)

    print(f"Created {HIST_PATH} with {len(rows)} rows.")


if __name__ == "__main__":
    build_dataset()
