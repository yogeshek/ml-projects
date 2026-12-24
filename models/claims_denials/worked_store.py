"""
Where the dashboard keeps the "Mark as worked" clicks (2026-12-24). Local version: one SQLite file (git-ignored, artifacts/).

Every click ADDS a row, nothing is overwritten: the newest row of a charge is its current status, the older rows are its history.
For Snowflake, keep the same columns in a table and replace save() / read(); worked_by then comes from the login.
"""
import os
import sqlite3
from contextlib import closing

import pandas as pd

COLUMNS = ['charge_id', 'status', 'action_taken', 'note', 'worked_by', 'worked_at', 'denial_risk', 'likely_reason', 'model_version']
NOT_WORKED = 'Not worked'
STATUSES = ['Worked', 'In progress', 'No action needed', NOT_WORKED]      # 'Not worked' undoes an earlier click
ACTIONS = ['Added or changed a modifier', 'Corrected a code or diagnosis', 'Got an authorization or referral',
           'Fixed the insurance or payer order', 'Checked eligibility', 'Added missing information',
           'Checked the contract or payer policy', 'Other']
CREATE = f"CREATE TABLE IF NOT EXISTS worked_status (id INTEGER PRIMARY KEY AUTOINCREMENT, {', '.join(COLUMNS)})"


def save(path, row):
    """Add one click. row: dict with the COLUMNS (worked_at is filled in here)."""
    row = {**row, 'worked_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
    with closing(sqlite3.connect(path, timeout=10)) as con, con:
        con.execute(CREATE)
        con.execute(f"INSERT INTO worked_status ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                    [row.get(c) for c in COLUMNS])


def read(path):
    """All clicks, oldest first (empty table when nothing was saved yet)."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS)
    with closing(sqlite3.connect(path, timeout=10)) as con, con:
        con.execute(CREATE)
        return pd.read_sql(f"SELECT {', '.join(COLUMNS)} FROM worked_status ORDER BY id", con)
