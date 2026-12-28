"""Alembic environment: connects as the database owner and compares against cableguard.common.db models."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from cableguard.common.db import EVALUATION_SCHEMA, Base, database_url

config = context.config
if config.config_file_name is not None:
    # disable_existing_loggers=False: by default fileConfig switches off every logger that already exists,
    # which silences the application's own logs whenever migrations run inside the same program (e.g. tests).
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata

# Only our own schemas. TimescaleDB adds internal schemas (_timescaledb_catalog, ...) that
# autogenerate must never try to create or drop.
OWN_SCHEMAS = {None, "public", EVALUATION_SCHEMA}


def include_name(name, type_, parent_names):
    if type_ == "schema":
        return name in OWN_SCHEMAS
    return True


def _configure(**kwargs) -> None:
    context.configure(
        target_metadata=target_metadata,
        include_schemas=True,
        include_name=include_name,
        compare_type=True,
        **kwargs,
    )


def run_migrations_offline() -> None:
    """Print the SQL instead of running it: `alembic upgrade head --sql`."""
    _configure(url=database_url("owner"), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    # Tests can pass an open connection; otherwise connect as the owner from .env.
    connection = config.attributes.get("connection")
    if connection is not None:
        _configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
        return

    engine = create_engine(database_url("owner"), poolclass=pool.NullPool)
    with engine.connect() as connection:
        _configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
