
import pandas as pd
import numpy as np
from pathlib import Path


# ==================================================
# STEP 1: FIND THE DATASET
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    /"synthetic_data.csv"
)


# ==================================================
# STEP 2: LOAD CSV INTO PANDAS DATAFRAME
# ==================================================

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET LOADED ==========\n")

print("Dataset loaded successfully!")


# ==================================================
# STEP 3: DISPLAY FIRST FIVE RECORDS
# ==================================================

print("\n========== FIRST FIVE RECORDS ==========\n")

print(df.head())


# ==================================================
# STEP 4: DISPLAY LAST FIVE RECORDS
# ==================================================

print("\n========== LAST FIVE RECORDS ==========\n")

print(df.tail())


# ==================================================
# STEP 5: UNDERSTAND DATASET DIMENSIONS
# ==================================================

print("\n========== DATASET SHAPE ==========\n")

print("Rows and Columns:", df.shape)

print("Total Records:", df.shape[0])

print("Total Columns:", df.shape[1])


# ==================================================
# STEP 6: DISPLAY COLUMN NAMES
# ==================================================

print("\n========== COLUMN NAMES ==========\n")

print(df.columns.tolist())


# ==================================================
# STEP 7: UNDERSTAND DATA TYPES
# ==================================================

print("\n========== DATASET INFORMATION ==========\n")

df.info()


# ==================================================
# STEP 8: STATISTICAL SUMMARY
# ==================================================

print("\n========== DATASET SUMMARY ==========\n")

print(df.describe(include="all"))


# ==================================================
# STEP 9: CHECK MISSING VALUES
# ==================================================

print("\n========== MISSING VALUES ==========\n")

print(df.isnull().sum())


# ==================================================
# STEP 10: CHECK DUPLICATE RECORDS
# ==================================================

print("\n========== DUPLICATE ANALYSIS ==========\n")

print("Duplicate rows:", df.duplicated().sum())

print(
    "Duplicate complaint descriptions:",
    df["complaint"].duplicated().sum()
)


# ==================================================
# STEP 11: CATEGORY DISTRIBUTION
# ==================================================

print("\n========== CATEGORY DISTRIBUTION ==========\n")

category_counts = df["category"].value_counts()

print(category_counts)


# ==================================================
# STEP 12: CATEGORY PERCENTAGES
# ==================================================

print("\n========== CATEGORY PERCENTAGES ==========\n")

category_percentages = (
    df["category"]
    .value_counts(normalize=True)
    * 100
)

print(category_percentages.round(2))


# ==================================================
# STEP 13: COMPLAINT TEXT LENGTH ANALYSIS
# ==================================================

print("\n========== COMPLAINT LENGTH ANALYSIS ==========\n")

df["complaint_length"] = df["complaint"].str.len()

print(df["complaint_length"].describe())


# ==================================================
# STEP 14: CHECK UNIQUE VALUES
# ==================================================

print("\n========== UNIQUE VALUES ==========\n")

for column in df.columns:

    print(
        column,
        "->",
        df[column].nunique()
    )


# ==================================================
# STEP 15: FINAL DATASET SUMMARY
# ==================================================

print("\n========== FINAL SUMMARY ==========\n")

print("Total records:", len(df))

print("Unique categories:", df["category"].nunique())

print("Unique complaint descriptions:", df["complaint"].nunique())

print("Missing values:", df.isnull().sum().sum())

print("\n========== EDA COMPLETED ==========\n")


