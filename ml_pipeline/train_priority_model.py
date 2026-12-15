from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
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

def make_features(frame):
    # category is the FINAL category submitted by the student.
    return ("category " + frame["category"].astype(str)
            + " complaint " + frame["complaint"].astype(str))

def main():
    df = pd.read_csv(DATA)
    required = {"complaint_id", "complaint", "location", "category", "priority"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.dropna(subset=["complaint", "category", "priority"]).copy()
    for col in ["complaint", "category", "priority"]:
        df[col] = df[col].astype(str).str.strip()
    if not set(df.category).issubset(CATEGORIES):
        raise ValueError("Unknown category found.")
    if set(df.priority) != PRIORITIES:
        raise ValueError("Expected exactly Low, Medium, and High labels.")

    print("\n========== DATASET INFORMATION ==========")
    print("Records:", len(df))
    print("\nPriority distribution:\n", df.priority.value_counts())
    print("\nCategory distribution:\n", df.category.value_counts())

    X, y = make_features(df), df.priority
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                                  sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=2000,
                                           class_weight="balanced",
                                           random_state=42))
    ])
    print("\nTraining Logistic Regression...")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\n========== EVALUATION ==========")
    print(f"Accuracy: {accuracy_score(y_test, pred) * 100:.2f}%")
    print(f"Macro F1: {f1_score(y_test, pred, average='macro') * 100:.2f}%")
    print(classification_report(y_test, pred, labels=["Low", "Medium", "High"],
                                zero_division=0))
    print("Confusion matrix (Low, Medium, High):")
    print(confusion_matrix(y_test, pred, labels=["Low", "Medium", "High"]))

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    metadata = {
        "model": "Logistic Regression",
        "features": ["complaint text", "final student-submitted category"],
        "target": "priority",
        "dataset_records": int(len(df)),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "split": "Stratified 80/20",
        "random_state": 42,
        "note": "Synthetic prototype data; validate with independent human-reviewed complaints."
    }
    META_PATH.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    print("\nSaved model:", MODEL_PATH)
    print("Saved metadata:", META_PATH)

    sample_text = "The projector is not working during today's lecture."
    final_category = "Electrical"
    sample = f"category {final_category} complaint {sample_text}"
    print("\nSample final category:", final_category)
    print("Sample predicted priority:", model.predict([sample])[0])

if __name__ == "__main__":
    main()
