
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(
    "synthetic_data.csv"
)

print("Total records:", len(df))


# ==========================================
# STEP 2: SEPARATE FEATURES AND TARGET
# ==========================================

X = df["complaint"]
y = df["category"]


# ==========================================
# STEP 3: TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# STEP 4: TF-IDF VECTORIZATION
# ==========================================

vectorizer = TfidfVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)

X_test_vectorized = vectorizer.transform(X_test)

print("\n========== VECTORIZATION ==========")

print("Training matrix:", X_train_vectorized.shape)
print("Testing matrix:", X_test_vectorized.shape)


# ==========================================
# STEP 5: TRAIN LOGISTIC REGRESSION
# ==========================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train_vectorized, y_train)

print("\nModel training completed!")


# ==========================================
# STEP 6: EXTRACT FEATURE NAMES
# ==========================================

feature_names = vectorizer.get_feature_names_out()

print("\nTotal vocabulary features:", len(feature_names))


# ==========================================
# STEP 7: INSPECT TOP FEATURES PER CATEGORY
# ==========================================

print("\n========== TOP 15 FEATURES PER CATEGORY ==========")

for class_index, category in enumerate(model.classes_):

    print(f"\nCATEGORY: {category}")

    # Get coefficients for this category
    category_coefficients = model.coef_[class_index]

    # Sort coefficient indexes from highest to lowest
    top_feature_indexes = category_coefficients.argsort()[::-1][:15]

    print("\nWord / Feature              Coefficient")
    print("----------------------------------------")

    for index in top_feature_indexes:

        word = feature_names[index]

        coefficient = category_coefficients[index]

        print(f"{word:<28} {coefficient:.4f}")


# ==========================================
# STEP 8: INSPECT SPECIFIC WORDS
# ==========================================

print("\n========== TARGETED WORD ANALYSIS ==========")

target_words = [
    "electricity",
    "lights",
    "light",
    "lecture",
    "computer",
    "laboratory",
    "lab",
    "classroom",
    "projector",
    "fan",
    "network",
    "internet"
]

feature_to_index = {
    word: index
    for index, word in enumerate(feature_names)
}

for word in target_words:

    if word not in feature_to_index:

        print(f"\n{word}: Not present in vocabulary")

        continue

    word_index = feature_to_index[word]

    print(f"\nWORD: {word}")

    for class_index, category in enumerate(model.classes_):

        coefficient = model.coef_[class_index][word_index]

        print(
            f"{category:<25} {coefficient:.4f}"
        )


print("\n========== FEATURE INSPECTION COMPLETED ==========")
