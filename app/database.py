"""
Database configuration.

The project spec (slide 5) calls for MySQL in production. For this stage of
the build (registration -> login -> home screen) we default to a local
SQLite file so the app runs with zero external setup. To point it at MySQL
instead, set the DATABASE_URL environment variable, e.g.:

    export DATABASE_URL="mysql+pymysql://user:password@localhost:3306/interview_system"

and install PyMySQL (see requirements.txt).
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./interview_system.db")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
if DATABASE_URL.startswith("sqlite"):
    from sqlalchemy import event

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _record):
        # WAL lets the report-polling reads run while a background task writes;
        # synchronous=NORMAL is the standard safe pairing and avoids an fsync per commit.
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """FastAPI dependency that yields a DB session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def ensure_columns(engine_, additions: dict) -> None:
    """
    Tiny additive migration: Base.metadata.create_all() creates missing
    *tables* but never adds new *columns* to a table that already exists,
    so a database file created by an earlier version of this app would
    fail with "no such column" after an upgrade. `additions` maps
    table -> {column: "SQL type + default"}; anything missing is added.
    """
    from sqlalchemy import inspect, text

    inspector = inspect(engine_)
    existing_tables = set(inspector.get_table_names())
    with engine_.begin() as conn:
        for table, columns in additions.items():
            if table not in existing_tables:
                continue
            present = {c["name"] for c in inspector.get_columns(table)}
            for name, ddl in columns.items():
                if name not in present:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
