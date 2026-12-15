
# import pandas as pd

# from pathlib import Path

# from sklearn.model_selection import train_test_split
# from sklearn.pipeline import Pipeline
# from sklearn.feature_extraction.text import TfidfVectorizer

# from sklearn.linear_model import LogisticRegression
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.ensemble import RandomForestClassifier

# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     classification_report,
#     confusion_matrix
# )


# # ==========================================
# # 1. LOAD DATASET
# # ==========================================

# BASE_DIR = Path(__file__).resolve().parent

# DATA_PATH = BASE_DIR / "synthetic_data.csv"

# df = pd.read_csv(DATA_PATH)

# print("\n========== DATASET INFORMATION ==========")

# print("Total records:", len(df))
# print("\nCategory distribution:")
# print(df["category"].value_counts())


# # ==========================================
# # 2. PREPARE DATA
# # ==========================================

# df = df.dropna(subset=["complaint", "category"])

# X = df["complaint"].astype(str)
# y = df["category"].astype(str)

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.20,
#     random_state=42,
#     stratify=y
# )

# print("\n========== DATA SPLIT ==========")

# print("Training records:", len(X_train))
# print("Testing records:", len(X_test))


# # ==========================================
# # 3. DEFINE THREE MODELS
# # ==========================================

# models = {
#     "Logistic Regression": LogisticRegression(
#         max_iter=1000,
#         random_state=42
#     ),

#     "Naive Bayes": MultinomialNB(),

#     "Random Forest": RandomForestClassifier(
#         n_estimators=200,
#         random_state=42,
#         class_weight="balanced",
#         n_jobs=-1
#     )
# }


# # ==========================================
# # 4. TRAIN AND EVALUATE
# # ==========================================

# results = []

# for model_name, classifier in models.items():

#     print("\n" + "=" * 55)
#     print("MODEL:", model_name)
#     print("=" * 55)

#     # Each model gets its own TF-IDF vectorizer.
#     # The vectorizer learns vocabulary only from training data.

#     pipeline = Pipeline([
#         (
#             "tfidf",
#             TfidfVectorizer(
#                 ngram_range=(1, 2)
#             )
#         ),
#         ("classifier", classifier)
#     ])

#     # Train
#     pipeline.fit(X_train, y_train)

#     # Predict
#     predictions = pipeline.predict(X_test)

#     # Calculate metrics
#     accuracy = accuracy_score(y_test, predictions)

#     precision = precision_score(
#         y_test,
#         predictions,
#         average="macro",
#         zero_division=0
#     )

#     recall = recall_score(
#         y_test,
#         predictions,
#         average="macro",
#         zero_division=0
#     )

#     f1 = f1_score(
#         y_test,
#         predictions,
#         average="macro",
#         zero_division=0
#     )

#     results.append({
#         "Model": model_name,
#         "Accuracy": round(accuracy * 100, 2),
#         "Precision": round(precision * 100, 2),
#         "Recall": round(recall * 100, 2),
#         "F1 Score": round(f1 * 100, 2)
#     })

#     # Detailed evaluation
#     print("\nClassification Report:\n")

#     print(
#         classification_report(
#             y_test,
#             predictions,
#             zero_division=0
#         )
#     )

#     print("Confusion Matrix:\n")

#     print(
#         confusion_matrix(
#             y_test,
#             predictions,
#             labels=sorted(y.unique())
#         )
#     )


# # ==========================================
# # 5. COMPARE ALL MODELS
# # ==========================================

# results_df = pd.DataFrame(results)

# results_df = results_df.sort_values(
#     by="F1 Score",
#     ascending=False
# )

# print("\n========== MODEL COMPARISON ==========")

# print(results_df.to_string(index=False))


# # ==========================================
# # 6. SAVE RESULTS
# # ==========================================

# OUTPUT_PATH = BASE_DIR / "model_comparison_results.csv"

# results_df.to_csv(OUTPUT_PATH, index=False)

# print("\nResults saved successfully!")
# print("File:", OUTPUT_PATH)


# # ==========================================
# # 7. BEST MODEL
# # ==========================================

# best_model = results_df.iloc[0]

# print("\n========== BEST PERFORMING MODEL ==========")

# print("Model:", best_model["Model"])
# print("Accuracy:", best_model["Accuracy"], "%")
# print("F1 Score:", best_model["F1 Score"], "%")



#  compare independent model evaluation with generalization test and model comparison results.





import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "synthetic_data.csv"
TEST_PATH = BASE_DIR / "independent_evaluation_results.csv"

OUTPUT_PATH = BASE_DIR / "independent_model_comparison.csv"


# ==========================================
# 2. LOAD DATA
# ==========================================

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("\n========== DATASET INFORMATION ==========")

print("Training records:", len(train_df))
print("Independent test records:", len(test_df))

print("\nIndependent evaluation columns:")
print(test_df.columns.tolist())


# ==========================================
# 3. IDENTIFY TEST COLUMNS
# ==========================================

def find_column(dataframe, possible_names):

    for name in possible_names:
        if name in dataframe.columns:
            return name

    raise ValueError(
        f"Could not find any of these columns: {possible_names}. "
        f"Available columns: {dataframe.columns.tolist()}"
    )


complaint_column = find_column(
    test_df,
    ["complaint", "complaint_text", "text"]
)

actual_column = find_column(
    test_df,
    ["actual_category", "actual", "category", "true_category"]
)


# ==========================================
# 4. PREPARE TRAINING AND TEST DATA
# ==========================================

train_df = train_df.dropna(
    subset=["complaint", "category"]
)

test_df = test_df.dropna(
    subset=[complaint_column, actual_column]
)

X_train = train_df["complaint"].astype(str)
y_train = train_df["category"].astype(str)

X_test = test_df[complaint_column].astype(str)
y_test = test_df[actual_column].astype(str)

# Check for exact text overlap
training_texts = set(X_train.str.strip().str.lower())

test_texts = set(X_test.str.strip().str.lower())

overlap = training_texts.intersection(test_texts)

print("\n========== DATA VALIDATION ==========")

print("Valid independent test records:", len(X_test))
print("Exact text overlap:", len(overlap))

if overlap:
    raise ValueError(
        "Training and independent test data contain duplicate complaint text."
    )

if len(X_test) != 30:
    print("WARNING: Expected 30 independent complaints.")

if set(y_test) != set(y_train):
    raise ValueError(
        "Training and test datasets do not contain the same categories."
    )


# ==========================================
# 5. DEFINE MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Naive Bayes": MultinomialNB(),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}


# ==========================================
# 6. TRAIN AND EVALUATE
# ==========================================

results = []
predictions_by_model = {}

for model_name, classifier in models.items():

    print("\n" + "=" * 55)
    print("MODEL:", model_name)
    print("=" * 55)

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(ngram_range=(1, 2))
        ),
        ("classifier", classifier)
    ])

    # Train only on the original 900 synthetic records
    pipeline.fit(X_train, y_train)

    # Evaluate on the same 30 independent complaints
    predictions = pipeline.predict(X_test)

    predictions_by_model[model_name] = predictions

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "Macro F1": round(f1 * 100, 2)
    })

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=sorted(y_train.unique())
        )
    )


# ==========================================
# 7. COMPARE MODELS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["Macro F1", "Accuracy"],
    ascending=False
)

print("\n========== INDEPENDENT MODEL COMPARISON ==========")

print(results_df.to_string(index=False))


# ==========================================
# 8. SAVE COMPARISON RESULTS
# ==========================================

results_df.to_csv(OUTPUT_PATH, index=False)

print("\nComparison saved to:")
print(OUTPUT_PATH)


# ==========================================
# 9. SAVE INDIVIDUAL PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "complaint": X_test.reset_index(drop=True),
    "actual_category": y_test.reset_index(drop=True)
})

for model_name, predictions in predictions_by_model.items():

    prediction_df[model_name] = predictions

prediction_output = (
    BASE_DIR / "independent_model_predictions.csv"
)

prediction_df.to_csv(prediction_output, index=False)

print("\nIndividual predictions saved to:")
print(prediction_output)


# ==========================================
# 10. DISPLAY BEST MODEL
# ==========================================

best_model = results_df.iloc[0]

print("\n========== CURRENT BEST MODEL ==========")

print("Model:", best_model["Model"])
print("Accuracy:", best_model["Accuracy"], "%")
print("Macro F1:", best_model["Macro F1"], "%")

print(
    "\nNOTE: This script only compares models. "
    "It does not replace the production model."
)
