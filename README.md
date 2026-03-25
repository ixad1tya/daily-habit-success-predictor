# Daily Habit Success Predictor

A small machine learning project that predicts whether a daily habit will be completed based on behavior signals such as sleep, mood, energy, streak, and previous-day success.

The project also stores daily logs and generates a 30-day monthly report with simple data-driven insights.

## Why this project
Many habits fail because consistency is affected by sleep, mood, energy, and momentum. This project models that pattern in a simple, explainable way.

## Features
- Binary classification model for habit success prediction
- Daily logging of inputs, predictions, and actual outcome
- 30-day monthly report
- Graphs for trend analysis
- Simple, student-friendly implementation

## Tech stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- python-docx

## Project structure
```text
daily_habit_success_predictor/
├── app/
│   └── main.py
├── data/
│   ├── daily_log.csv
│   └── habit_data.csv
├── model/
│   └── train_model.py
├── report/
│   └── generate_report.py
├── scripts/
│   └── generate_sample_data.py
├── requirements.txt
└── README.md
```

## Input features
- Sleep hours
- Mood score (1-5)
- Energy score (1-5)
- Streak count
- Previous day success (0/1)

## Model used
Logistic Regression is used because it is:
- simple,
- easy to explain,
- suitable for binary classification,
- and gives probabilities.

## Setup

```bash
pip install -r requirements.txt
```

## How to run

### 1) Train the model
```bash
python model/train_model.py
```

### 2) Make a daily prediction and save the log
```bash
python app/main.py
```

### 3) Generate the monthly report
```bash
python report/generate_report.py
```

### 4) Regenerate sample training data if needed
```bash
python scripts/generate_sample_data.py
```

## Outputs
- `model/habit_model.pkl` - saved trained model
- `model/metrics.json` - training metrics
- `data/daily_log.csv` - daily records
- `report/monthly_report.md` - report summary
- `report/figures/` - report charts

## Development notes
This repository is organized to show a real student workflow:
1. data generation,
2. model training,
3. daily prediction,
4. report generation,
5. documentation.

## Future scope
- Streamlit dashboard
- Better dataset collected from real user behavior
- More models for comparison
- Personalized recommendations
