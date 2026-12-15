from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "priority_model.joblib"
ALLOWED_CATEGORIES = {"Electrical", "Infrastructure", "Cleanliness", "Water Supply", "Wi-Fi"}
priority_model = None

def load_priority_model():
    global priority_model
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train the model first by running train_priority_model.py.")
    priority_model = joblib.load(MODEL_PATH)
    return priority_model

def predict_priority(complaint: str, final_category: str):
    """Use the student's FINAL submitted category, not an unaccepted AI suggestion."""
    global priority_model
    if priority_model is None:
        load_priority_model()
    complaint = complaint.strip()
    final_category = final_category.strip()
    if not complaint:
        raise ValueError("Complaint text cannot be empty.")
    if final_category not in ALLOWED_CATEGORIES:
        raise ValueError(f"Unsupported final category: {final_category}")
    model_input = f"category {final_category} complaint {complaint}"
    predicted = priority_model.predict([model_input])[0]
    probabilities = {}
    if hasattr(priority_model, "predict_proba"):
        values = priority_model.predict_proba([model_input])[0]
        classes = priority_model.named_steps["classifier"].classes_
        probabilities = {str(c): round(float(p), 4) for c, p in zip(classes, values)}
    return {"priority": str(predicted), "probabilities": probabilities,
            "final_category_used": final_category}
