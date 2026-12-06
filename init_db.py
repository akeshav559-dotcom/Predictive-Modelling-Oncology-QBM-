import sqlite3
import os
from config import Config

def init_database():
    db_path = Config.DATABASE_PATH
    schema_path = os.path.join(Config.BASE_DIR, 'schema.sql')
    
    print(f"Initializing SQLite database at: {db_path}")
    
    if not os.path.exists(schema_path):
        print(f"Error: schema.sql not found at {schema_path}")
        return
        
    # Delete old database file to ensure new schema column is built
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
            print("Removed old database file to apply new schema changes.")
        except Exception as e:
            print(f"Notice: Could not remove old database file: {e}")
    
    conn = sqlite3.connect(db_path)
    try:
        with open(schema_path, 'r') as f:
            schema_sql = f.read()
        
        conn.executescript(schema_sql)
        conn.commit()
        print("Database initialized successfully with all tables.")
    except Exception as e:
        print(f"An error occurred during database initialization: {e}")
    finally:
        conn.close()

if __name__ == '__main__':
    init_database()
