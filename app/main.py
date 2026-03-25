from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model" / "habit_model.pkl"
LOG_PATH = ROOT / "data" / "daily_log.csv"

FEATURE_COLUMNS = ["sleep_hours", "mood", "energy", "streak", "prev_success"]


def load_model():
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def ask_float(prompt: str, minimum: float | None = None, maximum: float | None = None) -> float:
    while True:
        try:
            value = float(input(prompt))
            if minimum is not None and value < minimum:
                print(f"Enter a value >= {minimum}.")
                continue
            if maximum is not None and value > maximum:
                print(f"Enter a value <= {maximum}.")
                continue
            return value
        except ValueError:
            print("Enter a valid number.")


def ask_int(prompt: str, minimum: int | None = None, maximum: int | None = None) -> int:
    while True:
        try:
            value = int(input(prompt))
            if minimum is not None and value < minimum:
                print(f"Enter a value >= {minimum}.")
                continue
            if maximum is not None and value > maximum:
                print(f"Enter a value <= {maximum}.")
                continue
            return value
        except ValueError:
            print("Enter a valid whole number.")


def ensure_log_header() -> None:
    if not LOG_PATH.exists():
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "date",
                    "sleep_hours",
                    "mood",
                    "energy",
                    "streak",
                    "prev_success",
                    "predicted_success",
                    "prediction_probability",
                    "actual_success",
                ]
            )


def main() -> None:
    model = load_model()
    ensure_log_header()

    print("\nDaily Habit Success Predictor")
    print("-" * 34)

    date_str = input("Date (YYYY-MM-DD, leave blank for today): ").strip()
    if not date_str:
        date_str = datetime.now().strftime("%Y-%m-%d")

    sleep_hours = ask_float("Sleep hours (e.g. 7.5): ", minimum=0, maximum=24)
    mood = ask_int("Mood score (1-5): ", minimum=1, maximum=5)
    energy = ask_int("Energy score (1-5): ", minimum=1, maximum=5)
    streak = ask_int("Current streak count: ", minimum=0)
    prev_success = ask_int("Previous day success (0/1): ", minimum=0, maximum=1)

    features = np.array([[sleep_hours, mood, energy, streak, prev_success]], dtype=float)
    predicted_success = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1])

    print("\nPrediction Result")
    print("-" * 17)
    print("Predicted outcome:", "Success" if predicted_success == 1 else "Fail")
    print(f"Success probability: {probability * 100:.2f}%")

    actual_success = ask_int("Actual result today (0/1): ", minimum=0, maximum=1)

    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                date_str,
                sleep_hours,
                mood,
                energy,
                streak,
                prev_success,
                predicted_success,
                round(probability, 6),
                actual_success,
            ]
        )

    print(f"\nSaved today's log to {LOG_PATH.relative_to(ROOT)}")
    print("Done.")


if __name__ == "__main__":
    main()
