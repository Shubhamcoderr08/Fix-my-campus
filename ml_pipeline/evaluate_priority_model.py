"""Evaluate the saved FixMyCampus priority model on independent scenarios.
Run from ml_pipeline: python evaluate_priority_model.py
This script does not retrain or overwrite the model.
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "priority_independent_evaluation.csv"
MODEL_FILE = BASE / "artifacts" / "priority_model.joblib"
PREDICTIONS_FILE = BASE / "priority_evaluation_predictions.csv"
ERRORS_FILE = BASE / "priority_evaluation_misclassified.csv"

LABELS = ["Low", "Medium", "High"]
CATEGORIES = {"Electrical", "Infrastructure", "Cleanliness", "Water Supply", "Wi-Fi"}

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}. Run train_priority_model.py first."
        )

    data = pd.read_csv(DATA_FILE)
    required = {"complaint_id", "complaint", "location", "category", "priority"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")
    if data.empty or data[list(required)].isnull().any().any():
        raise ValueError("Dataset is empty or contains missing required values.")

    unknown_categories = set(data["category"].unique()) - CATEGORIES
    unknown_priorities = set(data["priority"].unique()) - set(LABELS)
    if unknown_categories:
        raise ValueError(f"Unknown categories: {sorted(unknown_categories)}")
    if unknown_priorities:
        raise ValueError(f"Unknown priorities: {sorted(unknown_priorities)}")
    if data["complaint"].astype(str).str.strip().duplicated().any():
        raise ValueError("Duplicate complaint descriptions found; review dataset.")

    model = joblib.load(MODEL_FILE)

    # Must match training: final submitted category + complaint text.
    X = [
        f"category {row.category} complaint {row.complaint}"
        for row in data.itertuples(index=False)
    ]
    actual = data["priority"].astype(str)
    predicted = model.predict(X)

    print("\\n========== INDEPENDENT DATASET ==========")
    print(f"Total evaluation records: {len(data)}")
    print("\\nPriority distribution:")
    print(data["priority"].value_counts().reindex(LABELS, fill_value=0))
    print("\\nCategory distribution:")
    print(data["category"].value_counts())

    print("\\n========== OVERALL METRICS ==========")
    print(f"Accuracy:           {accuracy_score(actual, predicted):.4f}")
    print(f"Macro precision:    {precision_score(actual, predicted, labels=LABELS, average='macro', zero_division=0):.4f}")
    print(f"Macro recall:       {recall_score(actual, predicted, labels=LABELS, average='macro', zero_division=0):.4f}")
    print(f"Macro F1-score:     {f1_score(actual, predicted, labels=LABELS, average='macro', zero_division=0):.4f}")
    print(f"Weighted precision: {precision_score(actual, predicted, labels=LABELS, average='weighted', zero_division=0):.4f}")
    print(f"Weighted recall:    {recall_score(actual, predicted, labels=LABELS, average='weighted', zero_division=0):.4f}")
    print(f"Weighted F1-score:  {f1_score(actual, predicted, labels=LABELS, average='weighted', zero_division=0):.4f}")

    print("\\n========== CLASSIFICATION REPORT ==========")
    print(classification_report(actual, predicted, labels=LABELS, zero_division=0))
    print("Confusion matrix (actual rows; predicted columns; Low, Medium, High):")
    print(confusion_matrix(actual, predicted, labels=LABELS))

    results = data.copy()
    results["predicted_priority"] = predicted
    results["correct"] = results["priority"] == results["predicted_priority"]
    results.to_csv(PREDICTIONS_FILE, index=False)
    errors = results.loc[~results["correct"]].copy()
    errors.to_csv(ERRORS_FILE, index=False)

    print("\\n========== ACCURACY BY CATEGORY ==========")
    print(
        results.groupby("category")["correct"]
        .agg(correct="sum", total="count")
        .assign(accuracy_percent=lambda x: x["correct"] / x["total"] * 100)
        .to_string()
    )
    print("\\n========== MISCLASSIFIED CASES ==========")
    print(f"Incorrect predictions: {len(errors)} / {len(results)}")
    if errors.empty:
        print("No errors on this evaluation set.")
    else:
        print(errors[["complaint_id", "category", "complaint", "priority", "predicted_priority"]].to_string(index=False))

    print("\\nSaved all predictions:", PREDICTIONS_FILE)
    print("Saved errors:", ERRORS_FILE)
    print("Note: this small manually authored set is diagnostic, not proof of production accuracy.")

if __name__ == "__main__":
    main()


