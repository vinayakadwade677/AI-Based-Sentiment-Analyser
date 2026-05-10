"""
init_db.py
----------
Standalone script to initialise (or re-verify) the SQLite database.
Run this once before starting the server for the first time.

Usage:
    python init_db.py
"""

from models import init_db

if __name__ == "__main__":
    init_db()
    print("Database ready at chathistory.db")
