# Predict Student Performance

Predict a student's final grade from **study hours**, **attendance**, and **previous grade** using a Random Forest regressor (scikit-learn).

## Project structure

```
student-performance-ml/
├── src/
│   ├── train_model.py   # Train model, evaluate, save artifact
│   └── predict.py       # Load model and predict (CLI or examples)
├── data/
│   └── student_data.csv # Sample student records
├── requirements.txt
├── README.md
└── student_performance_model.pkl   # Created after training
```

## Setup

```bash
pip install -r requirements.txt
```

## Train

From the project root:

```bash
python src/train_model.py
```

- Loads `data/student_data.csv`, validates columns and drops missing rows.
- Splits 75% train / 25% test, trains a `RandomForestRegressor`.
- Prints **MSE**, **MAE**, and **R²** on train and test sets.
- Prints **feature importance** (which inputs matter most).
- Saves the model and metadata to `student_performance_model.pkl`.

## Predict

After training, run:

```bash
python src/predict.py
```

This runs a few example predictions. To predict for a specific student:

```bash
python src/predict.py --hours 10 --attendance 90 --previous 75
```

Output is the predicted final grade (e.g. `Predicted final grade: 76.2`).

## Data

- **student_data.csv**: 28 rows. Columns: `student_id`, `study_hours`, `attendance`, `previous_grade`, `final_grade`.
- All numeric; model uses `study_hours`, `attendance`, `previous_grade` as features and `final_grade` as target.

## Metrics

- **MSE** (Mean Squared Error): lower is better.
- **MAE** (Mean Absolute Error): average absolute mistake in points.
- **R²**: fraction of variance explained; 1.0 is perfect.

## Output

- **student_performance_model.pkl**: Pickled dict with `model`, `feature_columns`, and `target_column` so `predict.py` can use it correctly.
