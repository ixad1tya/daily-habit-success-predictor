from __future__ import annotations

import json
from pathlib import Path
import pickle

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
datap = ROOT / "data" / "habit_data.csv"
modelpath = ROOT / "model" / "habit_model.pkl"
matricspath = ROOT / "model" / "metrics.json"
featurepath = ROOT / "model" / "feature_columns.json"


features_coulmn = ["sleep_hours", "mood", "energy", "streak", "prev_success"]
target_coulmn = "today_success"


def main() -> None:
    df = pd.read_csv(datap)

    X = df[features_coulmn]
    y = df[target_coulmn]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)

    metrics = {
        "accuracy": round(float(accuracy), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "classification_report": classification_report(y_test, preds, output_dict=True),
        "rows_used": int(len(df)),
        "features": features_coulmn,
    }

    modelpath.parent.mkdir(parents=True, exist_ok=True)
    with modelpath.open("wb") as f:
        pickle.dump(model, f)

    with matricspath.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with featurepath.open("w", encoding="utf-8") as f:
        json.dump(features_coulmn, f, indent=2)

    print(f"Model saved to: {modelpath}")
    print(f"Training accuracy: {accuracy:.4f}")
    print(f"Metrics saved to: {matricspath}")


if __name__ == "__main__":
    main()
