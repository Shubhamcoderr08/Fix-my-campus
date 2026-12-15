
import sqlite3
from pathlib import Path


# ==========================================
# 1. DATABASE CONNECTION AND SETUP
# ==========================================

# Store database in the same folder as main.py
DB_PATH = Path(__file__).resolve().parent / "fixmycampus.db"


def get_connection():
                                            
    connection = sqlite3.connect(DB_PATH)

    # Return rows that can be accessed using column names
    connection.row_factory = sqlite3.Row

    return connection



def initialize_database():

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # Create table if it does not exist
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS complaints (

                complaint_id INTEGER PRIMARY KEY AUTOINCREMENT,

                student_name TEXT NOT NULL,

                roll_number TEXT NOT NULL,

                complaint TEXT NOT NULL,

                location TEXT NOT NULL,

                category TEXT NOT NULL,

                status TEXT NOT NULL DEFAULT 'Pending'

            )
        """)

        # Inspect existing database columns
        cursor.execute("PRAGMA table_info(complaints)")

        columns = [row["name"] for row in cursor.fetchall()]

        # Migrate old column name to new column name
        if "description" in columns and "complaint" not in columns:

            cursor.execute("""
                ALTER TABLE complaints
                RENAME COLUMN description TO complaint
            """)

            print("Database column migrated successfully!")

        elif "complaint" in columns:

            print("Complaint column already exists!")

        connection.commit()

        print("Database initialized successfully!")

    finally:

        connection.close()

# ==========================================
# 2. CREATE - REGISTER A COMPLAINT
# ==========================================

def register_complaint():

    print("\n========== REGISTER NEW COMPLAINT ==========")

    student_name = input("Enter your name: ").strip()
    roll_number = input("Enter your roll number: ").strip()
    complaint = input("Describe your problem: ").strip()
    location = input("Where is the problem?: ").strip()
    category = input("Enter complaint category: ").strip()

    # Basic input validation
    if not all([
        student_name,
        roll_number,
        complaint,
        location,
        category
    ]):
        print("All fields are required!")
        return

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO complaints
            (
                student_name,
                roll_number,
                complaint,
                location,
                category,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            student_name,
            roll_number,
            complaint,
            location,
            category,
            "Pending"
        ))

        connection.commit()

        # Retrieve automatically generated ID
        complaint_id = cursor.lastrowid

        print("\nComplaint registered successfully!")
        print("Your Complaint ID:", complaint_id)

    except sqlite3.Error as error:

        print("Database error:", error)

    finally:
        connection.close()


# ==========================================
# 3. READ - VIEW ALL COMPLAINTS
# ==========================================

def view_complaints():

    print("\n========== ALL REGISTERED COMPLAINTS ==========")

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT * FROM complaints
            ORDER BY complaint_id
        """)

        records = cursor.fetchall()

        if not records:
            print("No complaints registered yet.")
            return

        for complaint in records:

            print("\n-----------------------------------")

            print("Complaint ID:", complaint["complaint_id"])
            print("Student Name:", complaint["student_name"])
            print("Roll Number:", complaint["roll_number"])
            print("Compplaint:", complaint["complaint"])
            print("Location:", complaint["location"])
            print("Category:", complaint["category"])
            print("Status:", complaint["status"])

        print("\nTotal Complaints:", len(records))

    except sqlite3.Error as error:

        print("Database error:", error)

    finally:
        connection.close()


# ==========================================
# 4. READ - SEARCH COMPLAINT BY ID
# ==========================================

def search_complaint():

    print("\n========== SEARCH COMPLAINT ==========")

    try:
        search_id = int(input("Enter Complaint ID: "))

    except ValueError:
        print("Please enter a valid numeric ID.")
        return

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT * FROM complaints
            WHERE complaint_id = ?
        """, (search_id,))

        complaint = cursor.fetchone()

        if complaint is None:

            print("Complaint not found!")

        else:

            print("\nComplaint Found!")

            print("Complaint ID:", complaint["complaint_id"])
            print("Student Name:", complaint["student_name"])
            print("Roll Number:", complaint["roll_number"])
            print("Complaint:", complaint["complaint"])
            print("Location:", complaint["location"])
            print("Category:", complaint["category"])
            print("Status:", complaint["status"])

    except sqlite3.Error as error:

        print("Database error:", error)

    finally:
        connection.close()


# ==========================================
# 5. UPDATE - UPDATE COMPLAINT STATUS
# ==========================================

def update_complaint():

    print("\n========== UPDATE COMPLAINT ==========")

    try:
        update_id = int(input("Enter Complaint ID to update: "))

    except ValueError:
        print("Please enter a valid numeric ID.")
        return

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # First check whether complaint exists
        cursor.execute("""
            SELECT * FROM complaints
            WHERE complaint_id = ?
        """, (update_id,))

        complaint = cursor.fetchone()

        if complaint is None:

            print("Complaint ID not found!")
            return

        print("\nStudent:", complaint["student_name"])
        print("Current Status:", complaint["status"])

        print("\nSelect New Status:")
        print("1. Pending")
        print("2. In Progress")
        print("3. Resolved")
        print("4. Rejected")

        choice = input("Enter your choice: ")

        status_options = {
            "1": "Pending",
            "2": "In Progress",
            "3": "Resolved",
            "4": "Rejected"
        }

        if choice not in status_options:

            print("Invalid status choice!")
            return

        new_status = status_options[choice]

        cursor.execute("""
            UPDATE complaints
            SET status = ?
            WHERE complaint_id = ?
        """, (new_status, update_id))

        connection.commit()

        print("\nComplaint updated successfully!")
        print("New Status:", new_status)

    except sqlite3.Error as error:

        print("Database error:", error)

    finally:
        connection.close()


# ==========================================
# 6. DELETE - DELETE A COMPLAINT
# ==========================================

def delete_complaint():

    print("\n========== DELETE COMPLAINT ==========")

    try:
        delete_id = int(input("Enter Complaint ID to delete: "))

    except ValueError:
        print("Please enter a valid numeric ID.")
        return

    connection = get_connection()

    try:

        cursor = connection.cursor()

        # Check whether complaint exists
        cursor.execute("""
            SELECT * FROM complaints
            WHERE complaint_id = ?
        """, (delete_id,))

        complaint = cursor.fetchone()

        if complaint is None:

            print("Complaint ID not found!")
            return

        print("\nComplaint Found!")
        print("Student:", complaint["student_name"])
        print("Complaint:", complaint["complaint"])

        confirmation = input(
            "\nAre you sure you want to delete? (yes/no): "
        )

        if confirmation.lower() == "yes":

            cursor.execute("""
                DELETE FROM complaints
                WHERE complaint_id = ?
            """, (delete_id,))

            connection.commit()

            print("Complaint deleted successfully!")

        else:

            print("Deletion cancelled.")

    except sqlite3.Error as error:

        print("Database error:", error)

    finally:
        connection.close()


# ==========================================
# 7. MAIN APPLICATION MENU
# ==========================================

def main():

    initialize_database()

    while True:

        print("\n===================================")
        print("       FIXMYCAMPUS SYSTEM")
        print("===================================")

        print("1. Register Complaint")
        print("2. View All Complaints")
        print("3. Search Complaint")
        print("4. Update Complaint Status")
        print("5. Delete Complaint")
        print("6. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":

            register_complaint()

        elif choice == "2":

            view_complaints()

        elif choice == "3":

            search_complaint()

        elif choice == "4":

            update_complaint()

        elif choice == "5":

            delete_complaint()

        elif choice == "6":

            print("\nThank you for using FixMyCampus!")
            print("Exiting application...")
            break

        else:

            print("Invalid choice! Please select 1 to 6.")


# ==========================================
# 8. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nApplication interrupted.")

