"""
Load the trained model and predict final_grade for one or more students.
Usage: python src/predict.py
       python src/predict.py --hours 10 --attendance 90 --previous 75
"""

import os
import pickle
import argparse
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MODEL_PATH = os.path.join(PROJECT_ROOT, "student_performance_model.pkl")


def load_model(path=None):
    """Load the saved artifact (model + feature names)."""
    path = path or MODEL_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model not found: {path}. Run train_model.py first.")
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(artifact, study_hours, attendance, previous_grade):
    """Predict final_grade for a single student."""
    row = {
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_grade": previous_grade,
    }
    cols = artifact["feature_columns"]
    X = pd.DataFrame([row])[cols]
    return float(artifact["model"].predict(X)[0])


def main():
    parser = argparse.ArgumentParser(description="Predict student final grade")
    parser.add_argument("--hours", type=float, help="Study hours per week")
    parser.add_argument("--attendance", type=float, help="Attendance percentage (0–100)")
    parser.add_argument("--previous", type=float, help="Previous grade (0–100)")
    parser.add_argument("--model", type=str, default=MODEL_PATH, help="Path to .pkl model")
    args = parser.parse_args()

    artifact = load_model(args.model)

    if args.hours is not None and args.attendance is not None and args.previous is not None:
        pred = predict(artifact, args.hours, args.attendance, args.previous)
        print(f"Predicted final grade: {pred:.1f}")
        return

    # No args: run a couple of example predictions
    print("No input given — showing example predictions.\n")
    examples = [
        (12, 92, 78),
        (6, 75, 58),
        (15, 96, 85),
    ]
    for h, a, p in examples:
        pred = predict(artifact, h, a, p)
        print(f"  study_hours={h}, attendance={a}%, previous_grade={p} → predicted final_grade={pred:.1f}")


if __name__ == "__main__":
    main()
