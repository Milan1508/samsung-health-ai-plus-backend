"""
repository/__init__.py
Factory for selecting the configured HealthRepository backend (sqlite or dynamodb).
"""

import os
from typing import Optional

from repository.base import HealthRepository
from repository.sqlite_repo import SQLiteHealthRepository


def get_health_repository(user_id: Optional[str] = None) -> HealthRepository:
    """
    Instantiate the configured HealthRepository implementation.
    Defaults to SQLite for local development and fails loudly on invalid/unconfigured modes.
    """
    backend = os.environ.get("HEALTH_REPOSITORY", "sqlite").strip().lower()
    if backend == "sqlite":
        return SQLiteHealthRepository()
    if backend == "dynamodb":
        raise RuntimeError(
            "HEALTH_REPOSITORY='dynamodb' is not yet enabled until DynamoDBHealthRepository "
            "is implemented in Sub-step 1.3."
        )
    raise ValueError(
        f"Unsupported HEALTH_REPOSITORY={backend!r}. Expected 'sqlite' or 'dynamodb'."
    )


__all__ = ["HealthRepository", "SQLiteHealthRepository", "get_health_repository"]
