"""
db.py -- database connection helpers shared by the API.

Two kinds of connection, deliberately separate:

  get_readonly_connection()  Used for anything that runs USER-SUPPLIED SQL
                             (/analyze, /predict, /suggest, and the timing
                             runs inside /optimize). The transaction itself
                             is READ ONLY, so even if a malicious statement
                             slipped past the input checks in main.py,
                             PostgreSQL would refuse to execute any write.
                             A statement_timeout also stops runaway queries.

  get_connection()           A normal read/write connection, used ONLY for
                             ADIE's own bookkeeping: logging observations,
                             recording feedback, and creating/dropping the
                             adie_idx_* indexes. It never executes SQL that
                             came from a request body.

Credentials come from environment variables, or from a .env file in the
project root (loaded below). Real environment variables win over .env.
"""
import os

import psycopg2
from dotenv import load_dotenv

# <project root>/.env  (this file lives in <project root>/api/)
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

DB_DSN = dict(
    host=os.getenv("ADIE_DB_HOST", "localhost"),
    dbname=os.getenv("ADIE_DB_NAME", "adie_dev"),
    user=os.getenv("ADIE_DB_USER", "postgres"),
    password=os.getenv("ADIE_DB_PASSWORD", "postgres"),
)

# Queries submitted through the API are cut off after this long.
USER_QUERY_TIMEOUT_MS = 30_000


def get_connection():
    """Read/write connection for ADIE's own bookkeeping (never user SQL)."""
    return psycopg2.connect(**DB_DSN)


def get_readonly_connection():
    """READ ONLY connection with a statement timeout, for user-supplied SQL.

    set_session(readonly=True) makes psycopg2 open every transaction with
    BEGIN READ ONLY. (The earlier approach -- running SET TRANSACTION READ
    ONLY on an autocommit connection -- silently did nothing, because in
    autocommit mode each statement is its own transaction.)"""
    conn = psycopg2.connect(**DB_DSN, options=f"-c statement_timeout={USER_QUERY_TIMEOUT_MS}")
    conn.set_session(readonly=True, autocommit=False)
    return conn
