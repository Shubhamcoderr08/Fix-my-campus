
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------
# STEP 1: DEFINE INDEPENDENT TEST DATA
# ---------------------------------------

test_data = [
    # Wi-Fi
    ("The campus internet is unavailable in the library.", "Wi-Fi"),
    ("My phone cannot connect to the college wireless network.", "Wi-Fi"),
    ("Online classes keep buffering because of poor internet.", "Wi-Fi"),
    ("The network connection drops whenever I enter the lab.", "Wi-Fi"),
    ("Wi-Fi authentication fails even with the correct password.", "Wi-Fi"),
    ("Internet access is extremely slow in the hostel study room.", "Wi-Fi"),

    # Infrastructure
    ("A classroom door hinge has broken.", "Infrastructure"),
    ("The ceiling has developed visible cracks.", "Infrastructure"),
    ("The college staircase railing is damaged.", "Infrastructure"),
    ("Several chairs in the auditorium are broken.", "Infrastructure"),
    ("The roof leaks whenever it rains.", "Infrastructure"),
    ("A section of the corridor flooring is damaged.", "Infrastructure"),

    # Electrical
    ("The laboratory computer monitor does not turn on.", "Electrical"),
    ("The classroom tube lights are not working.", "Electrical"),
    ("A switchboard is producing sparks.", "Electrical"),
    ("The lecture hall fan makes a loud electrical noise.", "Electrical"),
    ("The projector is not receiving power.", "Electrical"),
    ("The classroom microphone has stopped functioning.", "Electrical"),

    # Water Supply
    ("The drinking water tap near the office is dry.", "Water Supply"),
    ("Water is continuously leaking from the bathroom pipe.", "Water Supply"),
    ("The hostel water tank is not being filled.", "Water Supply"),
    ("There is no water available at the campus cooler.", "Water Supply"),
    ("The washroom faucet has very weak water flow.", "Water Supply"),
    ("The drinking water facility is temporarily unavailable.", "Water Supply"),

    # Cleanliness
    ("Dust has accumulated on the library tables.", "Cleanliness"),
    ("The cafeteria bins are overflowing with waste.", "Cleanliness"),
    ("The washroom has an unpleasant smell.", "Cleanliness"),
    ("Food leftovers are scattered around the canteen.", "Cleanliness"),
    ("The classroom floor is covered with litter.", "Cleanliness"),
    ("Garbage has not been collected from the garden area.", "Cleanliness"),
]

df = pd.DataFrame(
    test_data,
    columns=["complaint", "actual_category"]
)

categories = [
    "Cleanliness",
    "Electrical",
    "Infrastructure",
    "Water Supply",
    "Wi-Fi"
]

print("\n========== STEP 1: DATA VALIDATION ==========")

print("Total test complaints:", len(df))
print("\nCategory distribution:")
print(df["actual_category"].value_counts())

assert len(df) == 30
assert df["complaint"].notna().all()
assert df["complaint"].str.strip().ne("").all()
assert df["complaint"].is_unique
assert set(df["actual_category"].unique()) == set(categories)

# ---------------------------------------
# STEP 2: CHECK TRAINING DATA OVERLAP
# ---------------------------------------

training_df = pd.read_csv("synthetic_data.csv")

training_complaints = set(
    training_df["complaint"].astype(str).str.strip().str.lower()
)

test_complaints = set(
    df["complaint"].astype(str).str.strip().str.lower()
)

overlap = training_complaints.intersection(test_complaints)

print("\n========== STEP 2: DATA LEAKAGE CHECK ==========")
print("Exact overlapping complaints:", len(overlap))

if overlap:
    print("WARNING: Some test complaints already exist in training data.")
    print(overlap)
    raise ValueError("Remove overlapping complaints before evaluation.")

# ---------------------------------------
# STEP 3: LOAD SAVED MODEL
# ---------------------------------------

model_path = Path("artifacts/complaint_category_model.joblib")

model = joblib.load(model_path)

print("\n========== STEP 3: MODEL LOADED ==========")
print("Model:", model)
print("Model categories:", model.classes_)

assert set(model.classes_) == set(categories)

# ---------------------------------------
# STEP 4: MAKE PREDICTIONS
# ---------------------------------------

df["predicted_category"] = model.predict(df["complaint"])

df["correct_prediction"] = (
    df["actual_category"] == df["predicted_category"]
)

print("\n========== STEP 4: PREDICTIONS ==========")
print(df.to_string(index=False))

# ---------------------------------------
# STEP 5: EVALUATE MODEL
# ---------------------------------------

accuracy = accuracy_score(
    df["actual_category"],
    df["predicted_category"]
)

print("\n========== STEP 5: MODEL PERFORMANCE ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        df["actual_category"],
        df["predicted_category"],
        labels=categories,
        zero_division=0
    )
)

# ---------------------------------------
# STEP 6: CONFUSION MATRIX
# ---------------------------------------

matrix = confusion_matrix(
    df["actual_category"],
    df["predicted_category"],
    labels=categories
)

print("\n========== CONFUSION MATRIX ==========")
print("Category order:", categories)
print(matrix)

# ---------------------------------------
# STEP 7: ERROR ANALYSIS
# ---------------------------------------

incorrect = df[
    df["correct_prediction"] == False
]

print("\n========== ERROR ANALYSIS ==========")

print("Total complaints:", len(df))
print("Correct predictions:", len(df) - len(incorrect))
print("Incorrect predictions:", len(incorrect))

if len(incorrect) > 0:
    print("\nMisclassified complaints:")
    print(
        incorrect[
            ["complaint", "actual_category", "predicted_category"]
        ].to_string(index=False)
    )
else:
    print("All complaints classified correctly!")

# ---------------------------------------
# STEP 8: SAVE RESULTS
# ---------------------------------------

df.to_csv("independent_evaluation_results.csv", index=False)

print("\nResults saved to independent_evaluation_results.csv")

print("\n========== STEP 27 COMPLETED ==========")
