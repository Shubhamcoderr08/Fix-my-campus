
from pathlib import Path
import joblib

from ml_pipeline.category_text import normalize_complaint_text

# ==========================================
# 1. MODEL FILE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "ml_pipeline"
    / "artifacts"
    / "complaint_category_model.joblib"
)


# ==========================================
# 2. LOAD THE TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Trained ML model not found at: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("FixMyCampus ML model loaded successfully!")


# ==========================================
# 3. CATEGORY PREDICTION FUNCTION
# ==========================================

def predict_category(complaint_text: str):

    # Validate input type
    if not isinstance(complaint_text, str):

        raise ValueError(
            "Complaint must be a string."
        )

    complaint_text = complaint_text.strip()

    if not complaint_text:

        raise ValueError(
            "Complaint text cannot be empty."
        )

    # Predict category
    normalized_text = normalize_complaint_text(complaint_text)

    predicted_category = model.predict(
        [normalized_text]
    )[0]

    # Get model scores
    probabilities = model.predict_proba(
        [normalized_text]
    )[0]

    # Retrieve category names
    categories = model.classes_

    # Create category-score dictionary
    category_scores = {

        str(category): round(
            float(probability) * 100,
            2
        )

        for category, probability in zip(
            categories,
            probabilities
        )

    }

    # Highest score
    confidence_percent = round(
        float(max(probabilities)) * 100,
        2
    )

    return {

        "predicted_category": str(
            predicted_category
        ),

        "confidence_percent": confidence_percent,

        "category_scores": category_scores

    }
