from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "data" / "daily_log.csv"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
OUTPUT_MD = REPORT_DIR / "monthly_report.md"
OUTPUT_TXT = REPORT_DIR / "monthly_report.txt"


def safe_rate(series: pd.Series) -> float:
    series = series.dropna()
    return float(series.mean()) if len(series) else float("nan")


def main() -> None:
    df = pd.read_csv(LOG_PATH)

    required = {
        "date",
        "sleep_hours",
        "mood",
        "energy",
        "streak",
        "prev_success",
        "predicted_success",
        "prediction_probability",
        "actual_success",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Log file is missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    total_days = len(df)
    success_days = int(df["actual_success"].sum())
    success_rate = success_days / total_days if total_days else 0.0

    accuracy = accuracy_score(df["actual_success"], df["predicted_success"])
    cm = confusion_matrix(df["actual_success"], df["predicted_success"]).tolist()

    sleep_good = df.loc[df["sleep_hours"] >= 7, "actual_success"].mean()
    sleep_low = df.loc[df["sleep_hours"] < 7, "actual_success"].mean()
    mood_high = df.loc[df["mood"] >= 4, "actual_success"].mean()
    mood_low = df.loc[df["mood"] <= 2, "actual_success"].mean()
    energy_high = df.loc[df["energy"] >= 4, "actual_success"].mean()
    energy_low = df.loc[df["energy"] <= 2, "actual_success"].mean()

    avg_prob_success = df.loc[df["actual_success"] == 1, "prediction_probability"].mean()
    avg_prob_fail = df.loc[df["actual_success"] == 0, "prediction_probability"].mean()

    best_day = df.loc[df["actual_success"] == 1].sort_values("prediction_probability", ascending=False).head(1)
    worst_day = df.loc[df["actual_success"] == 0].sort_values("prediction_probability", ascending=True).head(1)

    streak_success = df.groupby(pd.cut(df["streak"], bins=[-1, 0, 3, 7, 15, 100], labels=["0", "1-3", "4-7", "8-15", "16+"]))["actual_success"].mean()

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Plot 1: actual vs predicted by day
    plt.figure(figsize=(10, 4))
    plt.plot(df["date"], df["actual_success"], marker="o", linestyle="-", label="Actual")
    plt.plot(df["date"], df["predicted_success"], marker="s", linestyle="--", label="Predicted")
    plt.title("Daily Habit Outcome")
    plt.xlabel("Date")
    plt.ylabel("Success (0/1)")
    plt.ylim(-0.2, 1.2)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "daily_outcomes.png", dpi=200)
    plt.close()

    # Plot 2: sleep vs actual success
    plt.figure(figsize=(7, 4))
    plt.scatter(df["sleep_hours"], df["actual_success"])
    plt.title("Sleep Hours vs Habit Success")
    plt.xlabel("Sleep Hours")
    plt.ylabel("Success (0/1)")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sleep_vs_success.png", dpi=200)
    plt.close()

    # Plot 3: mood vs actual success
    plt.figure(figsize=(7, 4))
    plt.scatter(df["mood"], df["actual_success"])
    plt.title("Mood vs Habit Success")
    plt.xlabel("Mood (1-5)")
    plt.ylabel("Success (0/1)")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "mood_vs_success.png", dpi=200)
    plt.close()

    # Write markdown summary
    md = f"""# Monthly Habit Report

Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M")}

## Summary
- Total tracked days: **{total_days}**
- Completed days: **{success_days}**
- Habit success rate: **{success_rate:.1%}**
- Prediction accuracy: **{accuracy:.1%}**

## Model Results
- Confusion matrix: `{cm}`
- Average predicted probability on successful days: **{avg_prob_success:.2f}**
- Average predicted probability on failed days: **{avg_prob_fail:.2f}**

## Pattern Insights
- Sleep 7+ hours success rate: **{sleep_good:.1%}**
- Sleep below 7 hours success rate: **{sleep_low:.1%}**
- Mood 4-5 success rate: **{mood_high:.1%}**
- Mood 1-2 success rate: **{mood_low:.1%}**
- Energy 4-5 success rate: **{energy_high:.1%}**
- Energy 1-2 success rate: **{energy_low:.1%}**

## Streak Analysis
{streak_success.to_string()}

## Best Observed Day
{best_day.to_string(index=False) if len(best_day) else "No successful day recorded."}

## Worst Observed Day
{worst_day.to_string(index=False) if len(worst_day) else "No failed day recorded."}

## Charts
- `report/figures/daily_outcomes.png`
- `report/figures/sleep_vs_success.png`
- `report/figures/mood_vs_success.png`

## Notes
This report is generated from the daily log and can be re-run after every 30-day cycle.
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_text(md, encoding="utf-8")
    OUTPUT_TXT.write_text(md, encoding="utf-8")

    print(md)


if __name__ == "__main__":
    main()
