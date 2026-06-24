import sqlite3
import os
from datetime import datetime

DB_PATH = "deepfake_history.db"

def init_db():
    """Initializes the database and creates the scans table if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            prediction_label TEXT NOT NULL,
            confidence REAL NOT NULL,
            faces_detected INTEGER NOT NULL,
            saved_image_path TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_scan(filename, label, confidence, faces_detected, saved_image_path=""):
    """Inserts a new deepfake scan record into the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO scans (filename, timestamp, prediction_label, confidence, faces_detected, saved_image_path)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (filename, timestamp, label, confidence, faces_detected, saved_image_path))
    conn.commit()
    conn.close()

def get_scan_history():
    """Retrieves all previous scan records from the database ordered by latest first."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT filename, timestamp, prediction_label, confidence, faces_detected, saved_image_path 
        FROM scans 
        ORDER BY id DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows
