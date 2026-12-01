"""Helpers shared by test modules (not collected: the name matches no test pattern)."""


def migrate_to_latest():
    """Every app forward to its latest migration (the graph's leaf nodes).

    A test that migrates back to check a data migration calls this in its
    teardown, so no later test -- in whatever order -- finds migrations
    pending, and no test has to name the newest migration file.
    """
    from django.db import connection
    from django.db.migrations.executor import MigrationExecutor

    executor = MigrationExecutor(connection)
    executor.migrate(executor.loader.graph.leaf_nodes())
