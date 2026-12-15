
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ==========================================
# STEP 1: LOAD EXISTING DATASET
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
# STEP 2: TRAIN-TEST SPLIT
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
# STEP 4: TRAIN LOGISTIC REGRESSION
# ==========================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train_vectorized, y_train)

print("\nModel training completed!")


# ==========================================
# STEP 5: CREATE CHALLENGE DATASET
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
        "actual_category": "Classroom Equipment"
    },
    {
        "complaint": "The microphone in our lecture hall produces no sound.",
        "actual_category": "Classroom Equipment"
    },
    {
        "complaint": "The computer provided for teaching refuses to start.",
        "actual_category": "Classroom Equipment"
    },
    {
        "complaint": "The classroom speakers are producing distorted audio.",
        "actual_category": "Classroom Equipment"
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
# STEP 6: CONVERT CHALLENGE TEXT INTO TF-IDF
# ==========================================

X_challenge = challenge_df["complaint"]

X_challenge_vectorized = vectorizer.transform(X_challenge)


# ==========================================
# STEP 7: GENERATE PREDICTIONS
# ==========================================

predictions = model.predict(X_challenge_vectorized)


# ==========================================
# STEP 8: GENERATE CLASS PROBABILITIES
# ==========================================

probabilities = model.predict_proba(X_challenge_vectorized)

# Each row contains probabilities for all six categories.


# ==========================================
# STEP 9: GET CATEGORY NAMES
# ==========================================

categories = model.classes_

print("\nCategory order:", categories)


# ==========================================
# STEP 10: FIND MAXIMUM PROBABILITY
# ==========================================

confidence_scores = probabilities.max(axis=1)

# max(axis=1) finds the highest probability
# in each complaint's probability row.


# ==========================================
# STEP 11: FIND SECOND-HIGHEST PROBABILITY
# ==========================================

sorted_probabilities = -probabilities

top_two_probabilities = -__import__("numpy").sort(
    sorted_probabilities,
    axis=1
)[:, :2]

second_highest = top_two_probabilities[:, 1]


# ==========================================
# STEP 12: CALCULATE CONFIDENCE MARGIN
# ==========================================

confidence_margin = confidence_scores - second_highest


# ==========================================
# STEP 13: BUILD RESULTS DATAFRAME
# ==========================================

results = challenge_df.copy()

results["predicted_category"] = predictions

results["confidence"] = confidence_scores

results["second_highest_probability"] = second_highest

results["confidence_margin"] = confidence_margin

results["correct_prediction"] = (
    results["actual_category"]
    == results["predicted_category"]
)


# ==========================================
# STEP 14: ADD EACH CATEGORY'S PROBABILITY
# ==========================================

for index, category in enumerate(categories):

    results[f"probability_{category}"] = (
        probabilities[:, index]
    )


# ==========================================
# STEP 15: DISPLAY PREDICTIONS AND CONFIDENCE
# ==========================================

print("\n========== MODEL CONFIDENCE ANALYSIS ==========\n")

display_columns = [
    "complaint",
    "actual_category",
    "predicted_category",
    "confidence",
    "second_highest_probability",
    "confidence_margin",
    "correct_prediction"
]

print(
    results[display_columns].to_string(index=False)
)


# ==========================================
# STEP 16: DISPLAY ALL CATEGORY PROBABILITIES
# ==========================================

print("\n========== CATEGORY PROBABILITIES ==========\n")

probability_columns = [
    f"probability_{category}"
    for category in categories
]

print(
    results[
        ["complaint"] + probability_columns
    ].round(4).to_string(index=False)
)


# ==========================================
# STEP 17: SEPARATE CORRECT AND INCORRECT
# ==========================================

correct_results = results[
    results["correct_prediction"] == True
]

incorrect_results = results[
    results["correct_prediction"] == False
]

print("\n========== CORRECT PREDICTIONS ==========\n")

print(
    correct_results[
        display_columns
    ].to_string(index=False)
)

print("\n========== INCORRECT PREDICTIONS ==========\n")

print(
    incorrect_results[
        display_columns
    ].to_string(index=False)
)


# ==========================================
# STEP 18: COMPARE CONFIDENCE
# ==========================================

print("\n========== CONFIDENCE COMPARISON ==========\n")

if len(correct_results) > 0:

    print(
        "Average confidence for correct predictions:",
        round(correct_results["confidence"].mean(), 4)
    )

if len(incorrect_results) > 0:

    print(
        "Average confidence for incorrect predictions:",
        round(incorrect_results["confidence"].mean(), 4)
    )


# ==========================================
# STEP 19: FLAG LOW-CONFIDENCE PREDICTIONS
# ==========================================

CONFIDENCE_THRESHOLD = 0.70

results["review_required"] = (
    results["confidence"] < CONFIDENCE_THRESHOLD
)

print("\n========== HUMAN REVIEW FLAGS ==========\n")

print(
    "Confidence threshold:",
    CONFIDENCE_THRESHOLD
)

print(
    "Complaints requiring review:",
    results["review_required"].sum()
)

print(
    results[
        results["review_required"] == True
    ][display_columns].to_string(index=False)
)


# ==========================================
# STEP 20: FINAL SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========\n")

print("Total challenge complaints:", len(results))

print("Correct predictions:", len(correct_results))

print("Incorrect predictions:", len(incorrect_results))

print(
    "Average model confidence:",
    round(results["confidence"].mean(), 4)
)

print(
    "Average confidence margin:",
    round(results["confidence_margin"].mean(), 4)
)

print("\n========== STEP 27 COMPLETED ==========\n")
