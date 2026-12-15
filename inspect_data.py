
import sqlite3
from pathlib import Path

# ------------------------------------------------
# 1. Locate our existing SQLite database
# ------------------------------------------------

DB_PATH = Path(__file__).resolve().parent / "fixmycampus.db"


# ------------------------------------------------
# 2. Connect to the database
# ------------------------------------------------

connection = sqlite3.connect(DB_PATH)

print("\n========== FIXMYCAMPUS DATA AUDIT ==========\n")


# ------------------------------------------------
# 3. Check total number of complaints
# ------------------------------------------------

total_query = """
SELECT COUNT(*)
FROM complaints;
"""

total_complaints = connection.execute(
    total_query
).fetchone()[0]

print("Total complaints:", total_complaints)


# ------------------------------------------------
# 4. Check category distribution
# ------------------------------------------------

category_query = """
SELECT
    category,
    COUNT(*) AS total
FROM complaints
GROUP BY category
ORDER BY total DESC;
"""

category_data = connection.execute(
    category_query
).fetchall()

print("\nCategory Distribution:")

for category, total in category_data:
    print(f"{category}: {total}")


# ------------------------------------------------
# 5. Check status distribution
# ------------------------------------------------

status_query = """
SELECT
    status,
    COUNT(*) AS total
FROM complaints
GROUP BY status
ORDER BY total DESC;
"""

status_data = connection.execute(
    status_query
).fetchall()

print("\nStatus Distribution:")

for status, total in status_data:
    print(f"{status}: {total}")


# ------------------------------------------------
# 6. Check missing or empty values
# ------------------------------------------------

missing_query = """
SELECT
    SUM(
        CASE
            WHEN complaint IS NULL
                 OR TRIM(complaint) = ''
            THEN 1 ELSE 0
        END
    ) AS missing_complaints,

    SUM(
        CASE
            WHEN category IS NULL
                 OR TRIM(category) = ''
            THEN 1 ELSE 0
        END
    ) AS missing_categories

FROM complaints;
"""

missing_data = connection.execute(
    missing_query
).fetchone()

print("\nMissing Values:")
print("Missing complaint text:", missing_data[0])
print("Missing categories:", missing_data[1])


# ------------------------------------------------
# 7. Check duplicate complaint text
# ------------------------------------------------

duplicate_query = """
SELECT
    COUNT(*)
FROM (
    SELECT LOWER(TRIM(complaint))
    FROM complaints
    GROUP BY LOWER(TRIM(complaint))
    HAVING COUNT(*) > 1
);
"""

duplicate_count = connection.execute(
    duplicate_query
).fetchone()[0]

print("\nDuplicate complaint-text groups:", duplicate_count)


# ------------------------------------------------
# 8. Close database connection
# ------------------------------------------------

connection.close()

print("\n========== DATA AUDIT COMPLETED ==========\n")
