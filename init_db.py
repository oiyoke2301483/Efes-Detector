import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), 'database.db')

schema = '''
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    image_path TEXT,
    emotion TEXT,
    confidence REAL,
    timestamp TEXT
);
'''

if __name__ == '__main__':
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(schema)
    conn.commit()
    conn.close()
    print('Initialized database at', DB_PATH)
