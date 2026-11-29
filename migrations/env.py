import asyncio
import os

from alembic import context
from sqlalchemy.ext.asyncio import create_async_engine

from app.db.engine import async_url
from app.db.tables import metadata

# Read DATABASE_URL straight from the environment so `alembic` works without the
# GitHub settings the web app requires.
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://reviewer:reviewer@localhost:5432/reviewer",  # hygiene: allow (local dev only)
)


def run_migrations(connection) -> None:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    engine = create_async_engine(async_url(DATABASE_URL))
    async with engine.connect() as connection:
        await connection.run_sync(run_migrations)
    await engine.dispose()


asyncio.run(run_async_migrations())
