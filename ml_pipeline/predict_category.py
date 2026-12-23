
import joblib
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.category_text import normalize_complaint_text


# ==========================================
# STEP 1: DEFINE MODEL PATH
# ==========================================

MODEL_PATH = (
    BASE_DIR
    / "artifacts"
    / "complaint_category_model.joblib"
)


# ==========================================
# STEP 2: LOAD SAVED MODEL
# ==========================================

print("\n========== LOADING ML MODEL ==========")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# ==========================================
# STEP 3: CREATE PREDICTION FUNCTION
# ==========================================

def predict_complaint_category(complaint_text):

    # Remove unnecessary whitespace
    complaint_text = complaint_text.strip()

    # Validate input
    if not complaint_text:

        print("Please enter a valid complaint.")

        return

    # Predict category
    predicted_category = model.predict(
        [normalize_complaint_text(complaint_text)]
    )[0]

    # Get probability scores
    probabilities = model.predict_proba(
        [normalize_complaint_text(complaint_text)]
    )[0]

    # Get the highest probability
    confidence = probabilities.max()

    # Display results
    print("\n========== PREDICTION RESULT ==========")

    print("Complaint:", complaint_text)

    print("Predicted category:", predicted_category)

    print(
        "Top model probability:",
        round(confidence * 100, 2),
        "%"
    )

    print("\nAll category scores:")

    for category_name, probability in zip(
        model.classes_,
        probabilities
    ):

        print(
            f"{category_name:<25}: "
            f"{probability * 100:.2f}%"
        )

    print("=======================================")


# ==========================================
# STEP 4: INTERACTIVE PREDICTION LOOP
# ==========================================

print("\n========== FIXMYCAMPUS ML PREDICTOR ==========")

print("Enter a complaint to predict its category.")

print("Type 'exit' to stop the program.")


while True:

    complaint = input(
        "\nEnter your complaint: "
    )

    if complaint.strip().lower() == "exit":

        print("\nPrediction system closed.")

        break

    predict_complaint_category(complaint)
