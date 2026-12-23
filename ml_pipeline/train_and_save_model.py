
import pandas as pd
import joblib

from pathlib import Path
import sys

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ==========================================
# STEP 1: DEFINE PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.category_text import normalize_complaint_text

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

AUGMENTED_EXAMPLES = [
    ("The campus wifi is not working in the classroom.", "Wi-Fi"),
    ("I cannot connect to the campus wifi from the lecture hall.", "Wi-Fi"),
    ("Wifi keeps disconnecting during online class.", "Wi-Fi"),
    ("The classroom wireless network is down.", "Wi-Fi"),
    ("No internet is available over campus wifi.", "Wi-Fi"),
    ("The wifi signal in our classroom is weak.", "Wi-Fi"),
    ("My laptop cannot connect to wifi in the computer lab.", "Wi-Fi"),
    ("The college wifi is unavailable during lectures.", "Wi-Fi"),
    ("Campus WiFi keeps disconnecting while attending online lectures.", "Wi-Fi"),
    ("Students cannot access the wireless network from class.", "Wi-Fi"),
    ("The Wi-Fi is not working in my classroom.", "Wi-Fi"),
    ("Wifi is not working.", "Wi-Fi"),
    ("The classroom ceiling fan is broken.", "Electrical"),
    ("The fan in the classroom has stopped working.", "Electrical"),
    ("The classroom fan is not rotating.", "Electrical"),
    ("A broken ceiling fan in the classroom needs repair.", "Electrical"),
    ("The ceiling fan in the lecture room will not turn on.", "Electrical"),
    ("The fan in our classroom stopped working during class.", "Electrical"),
    ("The classroom fan is making a loud noise and needs repair.", "Electrical"),
    ("A classroom fan is not working.", "Electrical"),
]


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

augmented_df = pd.DataFrame(
    AUGMENTED_EXAMPLES,
    columns=["complaint", "category"]
)

if not set(augmented_df["category"]).issubset(EXPECTED_CATEGORIES):
    raise ValueError("Augmented examples contain an unsupported category.")


# ==========================================
# STEP 4: SEPARATE FEATURES AND TARGET
# ==========================================

X = pd.concat(
    [df["complaint"], augmented_df["complaint"]],
    ignore_index=True
).map(normalize_complaint_text)

y = pd.concat(
    [df["category"], augmented_df["category"]],
    ignore_index=True
)

print("\n========== FEATURES AND TARGET ==========")

print("Feature records:", len(X))
print("Target records:", len(y))
print("Targeted training examples added:", len(augmented_df))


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
    "My classroom fan is broken. Which category should I select?",
    "The projector is not turning on.",
    "The classroom bench is broken.",
    "The washroom is dirty.",
    "There is no drinking water.",
    "Campus Wi-Fi keeps disconnecting.",
    "WiFi is not working."
]

predictions = loaded_model.predict(
    [normalize_complaint_text(text) for text in test_complaints]
)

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
