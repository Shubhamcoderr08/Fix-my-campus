
import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ==========================================
# STEP 1: DEFINE PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "synthetic_data.csv"

ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "complaint_category_model.joblib"


# ==========================================
# STEP 2: DEFINE EXPECTED CATEGORIES
# ==========================================

EXPECTED_CATEGORIES = {
    "Electrical",
    "Infrastructure",
    "Cleanliness",
    "Water Supply",
    "Wi-Fi"
}


# ==========================================
# STEP 3: LOAD AND VALIDATE DATASET
# ==========================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

required_columns = {"complaint", "category"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Dataset must contain: {required_columns}"
    )

if df["complaint"].isna().any() or df["category"].isna().any():
    raise ValueError("Dataset contains missing complaint/category values.")

df["complaint"] = df["complaint"].astype(str).str.strip()
df["category"] = df["category"].astype(str).str.strip()

if (df["complaint"] == "").any():
    raise ValueError("Dataset contains empty complaints.")

actual_categories = set(df["category"].unique())

if actual_categories != EXPECTED_CATEGORIES:
    raise ValueError(
        f"Unexpected categories found: {actual_categories}"
    )

print("Total records:", len(df))

print("\nCategory distribution:")
print(df["category"].value_counts())


# ==========================================
# STEP 4: SEPARATE FEATURES AND TARGET
# ==========================================

X = df["complaint"]

y = df["category"]

print("\n========== FEATURES AND TARGET ==========")

print("Feature records:", len(X))
print("Target records:", len(y))


# ==========================================
# STEP 5: CREATE ML PIPELINE
# ==========================================

print("\n========== CREATING ML PIPELINE ==========")

model_pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer()
    ),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])

print("Pipeline created successfully!")


# ==========================================
# STEP 6: TRAIN MODEL
# ==========================================

print("\n========== TRAINING MODEL ==========")

model_pipeline.fit(X, y)

print("Model training completed!")


# ==========================================
# STEP 7: SAVE MODEL
# ==========================================

ARTIFACT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    model_pipeline,
    MODEL_PATH
)

print("\nModel saved at:")
print(MODEL_PATH)


# ==========================================
# STEP 8: LOAD AND VERIFY MODEL
# ==========================================

loaded_model = joblib.load(MODEL_PATH)

print("\n========== MODEL VERIFICATION ==========")

print("Model loaded successfully!")

print("Available categories:")
print(loaded_model.classes_)


# ==========================================
# STEP 9: TEST SAMPLE COMPLAINTS
# ==========================================

test_complaints = [
    "The classroom fan is not working.",
    "The projector is not turning on.",
    "The classroom bench is broken.",
    "The washroom is dirty.",
    "There is no drinking water.",
    "Campus Wi-Fi keeps disconnecting."
]

predictions = loaded_model.predict(test_complaints)

print("\n========== SAMPLE PREDICTIONS ==========")

for complaint, prediction in zip(
    test_complaints,
    predictions
):
    print("\nComplaint:", complaint)
    print("Predicted category:", prediction)


# ==========================================
# STEP 10: FINAL SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print("Algorithm: TF-IDF + Logistic Regression")

print("Training records:", len(X))

print("Number of categories:", y.nunique())

print("\nMODEL TRAINING AND SAVING COMPLETED!")
