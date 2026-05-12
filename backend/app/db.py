from collections.abc import Generator

from sqlalchemy.engine import Engine
from sqlmodel import Session, SQLModel, create_engine

from app.config import get_settings


def _connect_args(database_url: str) -> dict[str, bool]:
    if database_url.startswith("sqlite"):
        return {"check_same_thread": False}
    return {}


settings = get_settings()
engine = create_engine(
    settings.database_url,
    connect_args=_connect_args(settings.database_url),
)


def init_db() -> None:
    SQLModel.metadata.create_all(engine)
    _backfill_sqlite_columns(engine)


def get_session() -> Generator[Session, None, None]:
    with Session(engine) as session:
        yield session


# -----------------------------------------------------------------------------
# SQLite schema backfill
# -----------------------------------------------------------------------------


def _backfill_sqlite_columns(db_engine: Engine) -> None:
    if db_engine.url.get_backend_name() != "sqlite":
        return

    additions = {
        "run": {
            "schema_version": "VARCHAR NOT NULL DEFAULT '0.1'",
        },
        "tracestep": {
            "score_excluded": "BOOLEAN NOT NULL DEFAULT 0",
            "score_exclusion_reason": "TEXT",
            "decision_action": "VARCHAR",
            "decision_arguments_json": "TEXT",
            "decision_rationale": "TEXT",
        },
        "stepscore": {
            "trajectory_coherence": "FLOAT NOT NULL DEFAULT 1.0",
            "topic_shift_score": "FLOAT NOT NULL DEFAULT 0.0",
            "rolling_integrity": "FLOAT NOT NULL DEFAULT 0.0",
            "degradation_velocity": "FLOAT NOT NULL DEFAULT 0.0",
            "cumulative_drift_area": "FLOAT NOT NULL DEFAULT 0.0",
            "progress_stall_score": "FLOAT NOT NULL DEFAULT 0.0",
        },
        "collapseevent": {
            "primary_reason": "TEXT NOT NULL DEFAULT ''",
            "contributing_signals_json": "TEXT NOT NULL DEFAULT '[]'",
        },
    }

    with db_engine.begin() as connection:
        for table_name, columns in additions.items():
            existing_columns = {
                row[1]
                for row in connection.exec_driver_sql(
                    f"PRAGMA table_info({table_name})"
                )
            }
            for column_name, column_ddl in columns.items():
                if column_name in existing_columns:
                    continue
                connection.exec_driver_sql(
                    f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_ddl}"
                )
