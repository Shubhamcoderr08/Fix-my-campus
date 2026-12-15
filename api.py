# ==========================================
# FIXMYCAMPUS - REST API BACKEND
# FastAPI + SQLite + Pydantic + ML
# ==========================================

import sqlite3
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ml_service import predict_category

# Priority service is stored in ml_pipeline alongside its model artifacts.
# The fallback import also supports a setup where priority_service.py is in
# the project root. If the model cannot be imported, complaint registration
# still works and the complaint is marked for priority review.
try:
    from ml_pipeline.priority_service import predict_priority
    PRIORITY_MODEL_IMPORT_ERROR = None
except Exception as first_import_error:
    try:
        from priority_service import predict_priority
        PRIORITY_MODEL_IMPORT_ERROR = None
    except Exception as second_import_error:
        predict_priority = None
        PRIORITY_MODEL_IMPORT_ERROR = str(second_import_error)


# ==========================================
# 1. DATABASE CONFIGURATION
# ==========================================

DB_PATH = Path(__file__).resolve().parent / "fixmycampus.db"

PRIORITY_OPTIONS = ("Low", "Medium", "High")
CATEGORY_OPTIONS = (
    "Electrical",
    "Infrastructure",
    "Cleanliness",
    "Water Supply",
    "Wi-Fi",
)


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS complaints (
                complaint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                roll_number TEXT NOT NULL,
                complaint TEXT NOT NULL,
                location TEXT NOT NULL,
                category TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                predicted_priority TEXT,
                priority TEXT,
                priority_source TEXT NOT NULL DEFAULT 'Pending Review'
            )
        """)

        # Backward-compatible migration: add the priority fields to an
        # existing database without deleting or recreating existing records.
        cursor.execute("PRAGMA table_info(complaints)")
        existing_columns = {row[1] for row in cursor.fetchall()}

        new_columns = {
            "predicted_priority": "TEXT",
            "priority": "TEXT",
            "priority_source": "TEXT NOT NULL DEFAULT 'Pending Review'",
        }

        for column_name, column_type in new_columns.items():
            if column_name not in existing_columns:
                cursor.execute(
                    f"ALTER TABLE complaints ADD COLUMN {column_name} {column_type}"
                )

        connection.commit()
        print("Database initialized successfully!")

    finally:
        connection.close()


def get_priority_prediction(complaint_text: str, final_category: str):
    """Return a normalized priority prediction using the student's category."""
    if predict_priority is None:
        raise RuntimeError(
            "Priority model could not be loaded. Check ml_pipeline/priority_service.py "
            "and ml_pipeline/artifacts/priority_model.joblib."
        )

    result = predict_priority(complaint_text, final_category)

    if not isinstance(result, dict):
        raise RuntimeError("Priority service returned an unexpected response.")

    predicted_priority = (
        result.get("priority")
        or result.get("predicted_priority")
    )

    if predicted_priority not in PRIORITY_OPTIONS:
        raise RuntimeError(
            "Priority service did not return Low, Medium, or High."
        )

    return {
        "predicted_priority": predicted_priority,
        "priority": predicted_priority,
        "probabilities": result.get("probabilities", {}),
        "final_category_used": result.get("final_category_used", final_category),
    }


def try_get_priority_prediction(complaint_text: str, final_category: str):
    """Keep complaint registration available if the ML model is unavailable."""
    try:
        return get_priority_prediction(complaint_text, final_category)
    except Exception as error:
        print(f"Priority prediction unavailable: {error}")
        return None


# ==========================================
# 2. PYDANTIC REQUEST MODELS
# ==========================================

class ComplaintCreate(BaseModel):
    student_name: str = Field(min_length=1, max_length=100)
    roll_number: str = Field(min_length=1, max_length=30)
    complaint: str = Field(min_length=1, max_length=1000)
    location: str = Field(min_length=1, max_length=150)
    category: str = Field(min_length=1, max_length=100)


class ComplaintUpdate(BaseModel):
    student_name: str = Field(min_length=1, max_length=100)
    roll_number: str = Field(min_length=1, max_length=30)
    complaint: str = Field(min_length=1, max_length=1000)
    location: str = Field(min_length=1, max_length=150)
    category: str = Field(min_length=1, max_length=100)
    status: Literal[
        "Pending",
        "In Progress",
        "Resolved",
        "Rejected"
    ]


class StatusUpdate(BaseModel):
    status: Literal[
        "Pending",
        "In Progress",
        "Resolved",
        "Rejected"
    ]


class ComplaintPredictionRequest(BaseModel):
    complaint: str = Field(min_length=5, max_length=1000)


class PriorityPredictionRequest(BaseModel):
    complaint: str = Field(min_length=5, max_length=1000)
    final_category: Literal[
        "Electrical",
        "Infrastructure",
        "Cleanliness",
        "Water Supply",
        "Wi-Fi"
    ]


# ==========================================
# 3. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="FixMyCampus API",
    description="Campus Complaint Management System with ML assistance",
    version="2.2.0"
)


# ==========================================
# 4. CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# 5. DATABASE STARTUP
# ==========================================

@app.on_event("startup")
def startup():
    initialize_database()


# ==========================================
# 6. HOME ENDPOINT
# GET /
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to FixMyCampus API",
        "status": "Running successfully",
        "version": "2.2.0"
    }


# ==========================================
# 7. ML CATEGORY PREDICTION
# POST /predict-category
# ==========================================

@app.post("/predict-category")
def predict_complaint_category(request: ComplaintPredictionRequest):
    try:
        result = predict_category(request.complaint)

        return {
            "message": "Category prediction successful",
            "complaint": request.complaint.strip(),
            **result
        }

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


# ==========================================
# 8. ML PRIORITY PREDICTION
# POST /predict-priority
# ==========================================

@app.post("/predict-priority")
def predict_complaint_priority(request: PriorityPredictionRequest):
    try:
        result = get_priority_prediction(
            request.complaint.strip(),
            request.final_category
        )

        return {
            "message": "Priority prediction successful",
            "complaint": request.complaint.strip(),
            **result
        }

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Priority prediction is currently unavailable: {error}"
        )


# ==========================================
# 9. CREATE - REGISTER COMPLAINT
# POST /complaints
# ==========================================

@app.post("/complaints", status_code=201)
def create_complaint(complaint: ComplaintCreate):
    connection = get_connection()

    try:
        cursor = connection.cursor()

        clean_complaint = complaint.complaint.strip()
        clean_category = complaint.category.strip()

        # The backend runs the model again at submission time. This ensures
        # the saved prediction corresponds to the exact submitted text and
        # student-selected category, rather than trusting a browser value.
        priority_result = try_get_priority_prediction(
            clean_complaint,
            clean_category
        )

        predicted_priority = (
            priority_result["predicted_priority"]
            if priority_result else None
        )
        current_priority = predicted_priority
        priority_source = "ML" if predicted_priority else "Pending Review"

        cursor.execute("""
            INSERT INTO complaints
            (
                student_name,
                roll_number,
                complaint,
                location,
                category,
                status,
                predicted_priority,
                priority,
                priority_source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            complaint.student_name.strip(),
            complaint.roll_number.strip(),
            clean_complaint,
            complaint.location.strip(),
            clean_category,
            "Pending",
            predicted_priority,
            current_priority,
            priority_source
        ))

        connection.commit()
        complaint_id = cursor.lastrowid

        return {
            "message": "Complaint registered successfully",
            "complaint_id": complaint_id,
            "status": "Pending",
            "category": clean_category,
            "predicted_priority": predicted_priority,
            "priority": current_priority,
            "priority_source": priority_source
        }

    finally:
        connection.close()


# ==========================================
# 10. READ - VIEW ALL COMPLAINTS
# GET /complaints
# ==========================================

@app.get("/complaints")
def get_all_complaints():
    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT * FROM complaints
            ORDER BY complaint_id
        """)

        records = cursor.fetchall()

        return {
            "total_complaints": len(records),
            "complaints": [dict(record) for record in records]
        }

    finally:
        connection.close()


# ==========================================
# 11. READ - SEARCH COMPLAINT BY ID
# GET /complaints/{complaint_id}
# ==========================================

@app.get("/complaints/{complaint_id}")
def get_complaint(complaint_id: int):
    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT * FROM complaints
            WHERE complaint_id = ?
        """, (complaint_id,))

        complaint = cursor.fetchone()

        if complaint is None:
            raise HTTPException(status_code=404, detail="Complaint not found")

        return dict(complaint)

    finally:
        connection.close()


# ==========================================
# 12. UPDATE - UPDATE COMPLETE COMPLAINT
# PUT /complaints/{complaint_id}
# ==========================================

@app.put("/complaints/{complaint_id}")
def update_complaint(complaint_id: int, complaint: ComplaintUpdate):
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            "SELECT complaint_id FROM complaints WHERE complaint_id = ?",
            (complaint_id,)
        )
        existing_complaint = cursor.fetchone()

        if existing_complaint is None:
            raise HTTPException(status_code=404, detail="Complaint not found")

        # If the complaint text/category changes, refresh its ML suggestion.
        priority_result = try_get_priority_prediction(
            complaint.complaint.strip(),
            complaint.category.strip()
        )
        predicted_priority = (
            priority_result["predicted_priority"]
            if priority_result else None
        )
        priority_source = "ML" if predicted_priority else "Pending Review"

        cursor.execute("""
            UPDATE complaints
            SET
                student_name = ?,
                roll_number = ?,
                complaint = ?,
                location = ?,
                category = ?,
                status = ?,
                predicted_priority = ?,
                priority = ?,
                priority_source = ?
            WHERE complaint_id = ?
        """, (
            complaint.student_name.strip(),
            complaint.roll_number.strip(),
            complaint.complaint.strip(),
            complaint.location.strip(),
            complaint.category.strip(),
            complaint.status,
            predicted_priority,
            predicted_priority,
            priority_source,
            complaint_id
        ))

        connection.commit()

        return {
            "message": "Complaint updated successfully",
            "complaint_id": complaint_id,
            "new_status": complaint.status,
            "predicted_priority": predicted_priority,
            "priority": predicted_priority,
            "priority_source": priority_source
        }

    finally:
        connection.close()


# ==========================================
# 13. UPDATE COMPLAINT STATUS
# PATCH /complaints/{complaint_id}/status
# ==========================================

@app.patch("/complaints/{complaint_id}/status")
def update_complaint_status(complaint_id: int, status_data: StatusUpdate):
    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT * FROM complaints WHERE complaint_id = ?",
            (complaint_id,)
        )
        existing_complaint = cursor.fetchone()

        if existing_complaint is None:
            raise HTTPException(status_code=404, detail="Complaint not found")

        cursor.execute("""
            UPDATE complaints
            SET status = ?
            WHERE complaint_id = ?
        """, (status_data.status, complaint_id))

        connection.commit()

        cursor.execute(
            "SELECT * FROM complaints WHERE complaint_id = ?",
            (complaint_id,)
        )
        updated_complaint = cursor.fetchone()

        return {
            "message": "Complaint status updated successfully",
            "complaint": dict(updated_complaint)
        }

    finally:
        connection.close()


# ==========================================
# 14. DELETE - DELETE COMPLAINT
# DELETE /complaints/{complaint_id}
# ==========================================

@app.delete("/complaints/{complaint_id}")
def delete_complaint(complaint_id: int):
    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.execute(
            "DELETE FROM complaints WHERE complaint_id = ?",
            (complaint_id,)
        )

        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Complaint not found")

        connection.commit()

        return {
            "message": "Complaint deleted successfully",
            "complaint_id": complaint_id
        }

    finally:
        connection.close()


# ==========================================
# 15. DATABASE HEALTH CHECK
# GET /health
# ==========================================

@app.get("/health")
def health_check():
    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.execute("SELECT 1")

        return {
            "status": "healthy",
            "database": "connected",
            "category_ml_model": "available",
            "priority_ml_model": (
                "available" if predict_priority is not None else "unavailable"
            )
        }

    finally:
        connection.close()
