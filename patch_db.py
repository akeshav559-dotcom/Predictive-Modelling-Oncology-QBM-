import sqlite3
import os
from config import Config

def patch():
    db_path = Config.DATABASE_PATH
    print(f"Checking/Patching SQLite database at: {db_path}")
    
    if not os.path.exists(db_path):
        print("Database file does not exist yet. Run init_db.py first.")
        return
        
    conn = sqlite3.connect(db_path)
    try:
        # Attempt to add column dynamically
        conn.execute("ALTER TABLE predictions ADD COLUMN target_medicine TEXT DEFAULT 'Doxorubicin';")
        conn.commit()
        print("SUCCESS: target_medicine column successfully added to database.db!")
    except sqlite3.OperationalError as e:
        if "duplicate column name" in str(e).lower():
            print("INFO: target_medicine column already exists in database.db. No patch needed.")
        else:
            print(f"ERROR: SQLite error: {e}")
    except Exception as e:
        print(f"ERROR: Unexpected error: {e}")
    finally:
        conn.close()

if __name__ == '__main__':
    patch()
