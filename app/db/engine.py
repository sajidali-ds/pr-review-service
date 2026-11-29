from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine


def async_url(url: str) -> str:
    """Our DATABASE_URL is a plain postgresql:// URL; SQLAlchemy needs to be told to use
    the asyncpg driver."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix) :]
    return url


def create_engine(
    database_url: str, *, connect_timeout: float = 10.0, statement_timeout: float = 30.0
) -> AsyncEngine:
    """The one place a database connection is configured, so no connection is ever unbounded.

    * pool_pre_ping: test a pooled connection before using it, so a restarted database does
      not cause one failed request.
    * pool_timeout: waiting for a free pooled connection gives up instead of queueing forever.
    * connect_timeout: opening a connection (TCP + login).
    * statement_timeout: enforced by POSTGRES, so a stuck query is cancelled server-side even
      if our process is gone. command_timeout is the same limit enforced by the driver.
    * idle_in_transaction_session_timeout: a crashed worker cannot hold row locks forever.
    """
    return create_async_engine(
        async_url(database_url),
        pool_pre_ping=True,
        pool_timeout=connect_timeout,
        pool_recycle=1800,
        connect_args={
            "timeout": connect_timeout,
            "command_timeout": statement_timeout + 5,  # Postgres' own limit fires first
            "server_settings": {
                "statement_timeout": str(int(statement_timeout * 1000)),
                "idle_in_transaction_session_timeout": "60000",
                "application_name": "ai-pr-reviewer",
            },
        },
    )
