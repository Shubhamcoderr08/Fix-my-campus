
#  Evaluating the Model.



import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==================================================
# STEP 1: FIND PROJECT DIRECTORY
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR

    / "synthetic_data.csv"
)


# ==================================================
# STEP 2: LOAD DATASET
# ==================================================

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET LOADED ==========\n")

print("Total records:", len(df))


# ==================================================
# STEP 3: SEPARATE INPUT FEATURES AND TARGET
# ==================================================

X = df["complaint"]
y = df["category"]


# ==================================================
# STEP 4: TRAIN-TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========\n")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==================================================
# STEP 5: TF-IDF VECTORIZATION
# ==================================================

vectorizer = TfidfVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)

X_test_vectorized = vectorizer.transform(X_test)

print("\n========== VECTORIZATION ==========\n")

print("Training matrix:", X_train_vectorized.shape)
print("Testing matrix:", X_test_vectorized.shape)


# ==================================================
# STEP 6: CREATE MODEL
# ==================================================

model = LogisticRegression(max_iter=1000)

print("\nModel created: Logistic Regression")


# ==================================================
# STEP 7: TRAIN MODEL
# ==================================================

model.fit(X_train_vectorized, y_train)

print("\n========== TRAINING ==========\n")

print("Model training completed!")


# ==================================================
# STEP 8: MAKE PREDICTIONS
# ==================================================

y_pred = model.predict(X_test_vectorized)

print("\n========== PREDICTIONS ==========\n")

print("Predictions generated:", len(y_pred))


# ==================================================
# STEP 9: CALCULATE ACCURACY
# ==================================================

accuracy = accuracy_score(y_test, y_pred)


# ==================================================
# STEP 10: CALCULATE PRECISION
# ==================================================

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)


# ==================================================
# STEP 11: CALCULATE RECALL
# ==================================================

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)


# ==================================================
# STEP 12: CALCULATE F1-SCORE
# ==================================================

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)


# ==================================================
# STEP 13: DISPLAY OVERALL METRICS
# ==================================================

print("\n========== MODEL EVALUATION ==========\n")

print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score: {f1:.4f}")


# ==================================================
# STEP 14: CATEGORY-WISE CLASSIFICATION REPORT
# ==================================================

print("\n========== CLASSIFICATION REPORT ==========\n")

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)


# ==================================================
# STEP 15: GENERATE CONFUSION MATRIX
# ==================================================

labels = model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\n========== CONFUSION MATRIX ==========\n")

print("Category order:", labels)

print(cm)


# ==================================================
# STEP 16: VISUALIZE CONFUSION MATRIX
# ==================================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(
    cmap="Blues",
    values_format="d",
    xticks_rotation=45
)

plt.title("FixMyCampus - Complaint Category Confusion Matrix")

plt.tight_layout()

plt.show()


# ==================================================
# STEP 17: DISPLAY SAMPLE PREDICTIONS
# ==================================================

results = pd.DataFrame({
    "Complaint": X_test.reset_index(drop=True),
    "Actual Category": y_test.reset_index(drop=True),
    "Predicted Category": y_pred
})

results["Correct Prediction"] = (
    results["Actual Category"] == results["Predicted Category"]
)

print("\n========== SAMPLE PREDICTIONS ==========\n")

print(results.head(15).to_string(index=False))


# ==================================================
# STEP 18: DISPLAY INCORRECT PREDICTIONS
# ==================================================

incorrect_predictions = results[
    results["Correct Prediction"] == False
]

print("\n========== INCORRECT PREDICTIONS ==========\n")

print("Total incorrect predictions:", len(incorrect_predictions))

if len(incorrect_predictions) > 0:

    print(
        incorrect_predictions.head(20).to_string(index=False)
    )

else:

    print("No incorrect predictions in the test set!")


# ==================================================
# STEP 19: FINAL SUMMARY
# ==================================================

print("\n========== FINAL MODEL SUMMARY ==========\n")

print("Algorithm: Logistic Regression")

print("Training records:", len(X_train))

print("Testing records:", len(X_test))

print("Number of categories:", y.nunique())

print(f"Final Accuracy: {accuracy * 100:.2f}%")

print("\n========== STEP 25 COMPLETED ==========\n")
