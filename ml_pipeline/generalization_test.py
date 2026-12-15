
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# STEP 1: LOAD EXISTING SYNTHETIC DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR

    / "synthetic_data.csv"
)

df = pd.read_csv(DATA_PATH)

X = df["complaint"]
y = df["category"]


# ==========================================
# STEP 2: SPLIT EXISTING DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# STEP 3: TF-IDF VECTORIZATION
# ==========================================

vectorizer = TfidfVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)


# ==========================================
# STEP 4: TRAIN MODEL
# ==========================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train_vectorized, y_train)

print("\nModel training completed!")


# ==========================================
# STEP 5: CREATE INDEPENDENT CHALLENGE DATA
# ==========================================

challenge_data = [

    # Wi-Fi
    {
        "complaint": "My laptop connects to the campus network but websites do not load.",
        "actual_category": "Wi-Fi"
    },
    {
        "complaint": "The internet keeps disconnecting during online lectures.",
        "actual_category": "Wi-Fi"
    },
    {
        "complaint": "I cannot access the college wireless network from the reading room.",
        "actual_category": "Wi-Fi"
    },
    {
        "complaint": "The network signal is extremely weak near the computer lab.",
        "actual_category": "Wi-Fi"
    },

    # Infrastructure
    {
        "complaint": "There is a large crack developing on the corridor wall.",
        "actual_category": "Infrastructure"
    },
    {
        "complaint": "The staircase handrail is loose and feels unsafe.",
        "actual_category": "Infrastructure"
    },
    {
        "complaint": "Rainwater is entering the building through the damaged roof.",
        "actual_category": "Infrastructure"
    },
    {
        "complaint": "Several floor tiles have come loose near the main entrance.",
        "actual_category": "Infrastructure"
    },

    # Classroom Equipment
    {
        "complaint": "The projector displays a blank screen during presentations.",
        "actual_category": "Electrical"
    },
    {
        "complaint": "The microphone in our lecture hall produces no sound.",
        "actual_category": "Electrical"
    },
    {
        "complaint": "The computer provided for teaching refuses to start.",
        "actual_category": "Electrical"
    },
    {
        "complaint": "The classroom speakers are producing distorted audio.",
        "actual_category": "Electrical"
    },

    # Water Supply
    {
        "complaint": "No water is coming from the washroom taps.",
        "actual_category": "Water Supply"
    },
    {
        "complaint": "The drinking water dispenser has stopped releasing water.",
        "actual_category": "Water Supply"
    },
    {
        "complaint": "There is very low water pressure in the bathroom.",
        "actual_category": "Water Supply"
    },
    {
        "complaint": "The water cooler is empty and has not been refilled.",
        "actual_category": "Water Supply"
    },

    # Cleanliness
    {
        "complaint": "The washroom floor has not been cleaned for several days.",
        "actual_category": "Cleanliness"
    },
    {
        "complaint": "Garbage bags are overflowing near the college canteen.",
        "actual_category": "Cleanliness"
    },
    {
        "complaint": "The classroom has dust and litter scattered across the floor.",
        "actual_category": "Cleanliness"
    },
    {
        "complaint": "The corridor smells bad because waste has not been collected.",
        "actual_category": "Cleanliness"
    },

    # Electrical
    {
        "complaint": "The lights in our lecture room keep flickering.",
        "actual_category": "Electrical"
    },
    {
        "complaint": "A power socket near the library desk is not working.",
        "actual_category": "Electrical"
    },
    {
        "complaint": "The ceiling fan stopped rotating after a power fluctuation.",
        "actual_category": "Electrical"
    },
    {
        "complaint": "There is no electricity in the computer laboratory.",
        "actual_category": "Electrical"
    }

]

challenge_df = pd.DataFrame(challenge_data)


# ==========================================
# STEP 6: PREDICT CHALLENGE COMPLAINTS
# ==========================================

X_challenge = challenge_df["complaint"]

X_challenge_vectorized = vectorizer.transform(X_challenge)

predictions = model.predict(X_challenge_vectorized)


# ==========================================
# STEP 7: COMPARE ACTUAL AND PREDICTED
# ==========================================

results = challenge_df.copy()

results["predicted_category"] = predictions

results["correct_prediction"] = (
    results["actual_category"]
    == results["predicted_category"]
)


print("\n========== GENERALIZATION TEST ==========\n")

print(
    results[
        [
            "complaint",
            "actual_category",
            "predicted_category",
            "correct_prediction"
        ]
    ].to_string(index=False)
)


# ==========================================
# STEP 8: CALCULATE CHALLENGE ACCURACY
# ==========================================

challenge_accuracy = accuracy_score(
    results["actual_category"],
    results["predicted_category"]
)

print("\n========== CHALLENGE TEST METRICS ==========\n")

print(
    f"Challenge Accuracy: "
    f"{challenge_accuracy * 100:.2f}%"
)


# ==========================================
# STEP 9: CATEGORY-WISE PERFORMANCE
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========\n")

print(
    classification_report(
        results["actual_category"],
        results["predicted_category"],
        zero_division=0
    )
)


# ==========================================
# STEP 10: CONFUSION MATRIX
# ==========================================

labels = model.classes_

cm = confusion_matrix(
    results["actual_category"],
    results["predicted_category"],
    labels=labels
)

print("\n========== CHALLENGE CONFUSION MATRIX ==========\n")

print("Category order:", labels)

print(cm)


# ==========================================
# STEP 11: ERROR ANALYSIS
# ==========================================

incorrect = results[
    results["correct_prediction"] == False
]

print("\n========== ERROR ANALYSIS ==========\n")

print("Total challenge complaints:", len(results))

print("Correct predictions:", results["correct_prediction"].sum())

print("Incorrect predictions:", len(incorrect))


if len(incorrect) > 0:

    print("\nMisclassified complaints:\n")

    print(
        incorrect[
            [
                "complaint",
                "actual_category",
                "predicted_category"
            ]
        ].to_string(index=False)
    )

else:

    print("All challenge complaints were classified correctly.")


print("\n========== STEP 26 COMPLETED ==========\n")
