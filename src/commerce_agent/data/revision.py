"""Schema revision guard shared by the loaders (``make data``, ``make chunks``).

A loader states the oldest migration it needs; any later known revision is fine, so
adding a migration does not break earlier phases' commands.
"""

from __future__ import annotations

import asyncpg

# Alembic revisions in order. Append new revisions here when adding a migration.
REVISIONS: tuple[str, ...] = ("0001", "0002")


class SchemaRevisionError(RuntimeError):
    pass


async def current_revision(conn: asyncpg.Connection) -> str | None:
    if await conn.fetchval("SELECT to_regclass('alembic_version')") is None:
        return None
    value = await conn.fetchval("SELECT version_num FROM alembic_version")
    return None if value is None else str(value)


def check_revision(revision: str | None, minimum: str) -> None:
    if revision not in REVISIONS or REVISIONS.index(revision) < REVISIONS.index(minimum):
        raise SchemaRevisionError(
            f"schema revision is {revision!r}, need {minimum!r} or later; run `make migrate`"
        )
