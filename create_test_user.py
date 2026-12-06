import sqlite3
from werkzeug.security import generate_password_hash
import os

db_path = 'database.db'
if not os.path.exists(db_path):
    print("Database not found. Please run app.py first to initialize it.")
    exit(1)

conn = sqlite3.connect(db_path)
hashed_password = generate_password_hash('password123')
try:
    conn.execute(
        "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
        ('doctor', 'doctor@hospital.org', hashed_password)
    )
    conn.commit()
    print("==================================================")
    print("SUCCESS: Test researcher account created!")
    print("Use these credentials to log in on the website:")
    print("  Username: doctor")
    print("  Email:    doctor@hospital.org")
    print("  Password: password123")
    print("==================================================")
except sqlite3.IntegrityError:
    print("Notice: Test user 'doctor' (doctor@hospital.org) already exists in database.")
finally:
    conn.close()
