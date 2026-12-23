from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

BASE = Path(__file__).resolve().parent
DATA = BASE / "priority_dataset.csv"
ARTIFACTS = BASE / "artifacts"
MODEL_PATH = ARTIFACTS / "priority_model.joblib"
META_PATH = ARTIFACTS / "priority_model_metadata.json"  

CATEGORIES = {"Electrical", "Infrastructure", "Cleanliness", "Water Supply", "Wi-Fi"}
PRIORITIES = {"Low", "Medium", "High"}
SCENARIO_SIZE = 6
CLASSIFIER_C = 8.0

def make_features(frame):
    # category is the FINAL category submitted by the student.
    return ("category " + frame["category"].astype(str)
            + " complaint " + frame["complaint"].astype(str))

def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                                  sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=2000,
                                           class_weight="balanced",
                                           random_state=42,
                                           C=CLASSIFIER_C))
    ])

def main():
    df = pd.read_csv(DATA)
    required = {"complaint_id", "complaint", "location", "category", "priority"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[list(required)].isnull().any().any():
        raise ValueError("Dataset contains missing required values.")

    df = df.copy()
    for col in ["complaint", "category", "priority"]:
        df[col] = df[col].astype(str).str.strip()
    df["complaint_id"] = pd.to_numeric(
        df["complaint_id"], errors="raise"
    ).astype(int)
    if not set(df.category).issubset(CATEGORIES):
        raise ValueError("Unknown category found.")
    if set(df.priority) != PRIORITIES:
        raise ValueError("Expected exactly Low, Medium, and High labels.")

    expected_ids = list(range(1, len(df) + 1))
    if df["complaint_id"].tolist() != expected_ids:
        raise ValueError(
            "Priority data must retain its sequential complaint_id ordering "
            "to validate synthetic scenario groups."
        )

    scenario_groups = (df["complaint_id"] - 1) // SCENARIO_SIZE
    grouped_data = df.assign(_scenario_group=scenario_groups)
    group_sizes = grouped_data.groupby("_scenario_group").size()
    if (group_sizes != SCENARIO_SIZE).any():
        raise ValueError(
            f"Each synthetic scenario must contain {SCENARIO_SIZE} rows."
        )
    for column in ["category", "priority"]:
        if (
            grouped_data.groupby("_scenario_group")[column]
            .nunique()
            .ne(1)
            .any()
        ):
            raise ValueError(
                f"Each synthetic scenario must have one {column} label."
            )

    print("\n========== DATASET INFORMATION ==========")
    print("Records:", len(df))
    print("\nPriority distribution:\n", df.priority.value_counts())
    print("\nCategory distribution:\n", df.category.value_counts())

    X, y = make_features(df), df.priority
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )
    out_of_fold_predictions = pd.Series(index=df.index, dtype="object")

    print("\n========== GROUPED CROSS-VALIDATION ==========")
    print("Synthetic scenarios:", group_sizes.size)
    print("Rows per scenario:", SCENARIO_SIZE)

    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(X, y, groups=scenario_groups),
        start=1
    ):
        fold_model = make_model()
        fold_model.fit(X.iloc[train_indices], y.iloc[train_indices])
        out_of_fold_predictions.iloc[test_indices] = fold_model.predict(
            X.iloc[test_indices]
        )
        print(
            f"Fold {fold}: "
            f"{len(train_indices)} train / {len(test_indices)} validation rows"
        )

    pred = out_of_fold_predictions
    evaluation_accuracy = accuracy_score(y, pred)
    evaluation_macro_f1 = f1_score(y, pred, average="macro")

    print("\n========== EVALUATION ==========")
    print(f"Grouped accuracy: {evaluation_accuracy * 100:.2f}%")
    print(f"Grouped macro F1: {evaluation_macro_f1 * 100:.2f}%")
    print(classification_report(y, pred, labels=["Low", "Medium", "High"],
                                zero_division=0))
    print("Confusion matrix (Low, Medium, High):")
    print(confusion_matrix(y, pred, labels=["Low", "Medium", "High"]))

    ARTIFACTS.mkdir(exist_ok=True)
    print("\nTraining production model on all validated records...")
    model = make_model()
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    metadata = {
        "model": "Logistic Regression",
        "features": ["complaint text", "final student-submitted category"],
        "target": "priority",
        "dataset_records": int(len(df)),
        "training_records": int(len(df)),
        "validation_records_per_fold": int(len(df) / 5),
        "evaluation": "5-fold StratifiedGroupKFold",
        "grouping": f"{SCENARIO_SIZE} rows per synthetic scenario",
        "evaluation_accuracy": round(float(evaluation_accuracy), 4),
        "evaluation_macro_f1": round(float(evaluation_macro_f1), 4),
        "random_state": 42,
        "classifier_c": CLASSIFIER_C,
        "note": "Synthetic prototype data; validate with independent human-reviewed complaints."
    }
    META_PATH.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    print("\nSaved model:", MODEL_PATH)
    print("Saved metadata:", META_PATH)

    sample_text = "The projector is not working during today's lecture."
    final_category = "Electrical"
    print("\nSample final category:", final_category)
    sample = f"category {final_category} complaint {sample_text}"
    print("Sample predicted priority:", model.predict([sample])[0])

if __name__ == "__main__":
    main()
