"""
Predict Student Performance — training script.
Trains a RandomForest to predict final_grade from study_hours, attendance, previous_grade.
"""

import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Paths (works from project root or from src/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "student_data.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "student_performance_model.pkl")

RANDOM_STATE = 42
TEST_SIZE = 0.25
FEATURE_COLS = ["study_hours", "attendance", "previous_grade"]
TARGET_COL = "final_grade"


def load_data(path=None):
    """Load student CSV; validate columns and drop rows with missing values."""
    path = path or DATA_PATH
    df = pd.read_csv(path)
    required = FEATURE_COLS + [TARGET_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    df = df.dropna(subset=required)
    return df


def prepare_features_target(df):
    """Return feature matrix X and target vector y."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return X, y


def evaluate(y_true, y_pred, label="Test"):
    """Compute MSE, MAE, R² and return as dict."""
    return {
        "mse": mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "label": label,
    }


def print_metrics(metrics):
    """Pretty-print evaluation metrics."""
    m = metrics
    print(f"  {m['label']} — MSE: {m['mse']:.4f}, MAE: {m['mae']:.2f}, R²: {m['r2']:.4f}")


def main():
    df = load_data()
    print(f"Loaded {len(df)} student records from {os.path.basename(DATA_PATH)}.")

    X, y = prepare_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = RandomForestRegressor(random_state=RANDOM_STATE, n_estimators=100)
    model.fit(X_train, y_train)

    # Train and test metrics
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_metrics = evaluate(y_train, train_pred, "Train")
    test_metrics = evaluate(y_test, test_pred, "Test")
    print("\nMetrics:")
    print_metrics(train_metrics)
    print_metrics(test_metrics)

    # Feature importance (what drives predictions)
    importances = dict(zip(FEATURE_COLS, model.feature_importances_))
    print("\nFeature importance:")
    for name, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"  {name}: {imp:.3f}")

    # Save model + metadata so predict.py knows feature order
    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLS,
        "target_column": TARGET_COL,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
