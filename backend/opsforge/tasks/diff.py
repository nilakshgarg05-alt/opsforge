"""
Database diff: what changed between the seed world and the final world.

Every table's primary key is `id`. For each table:
  1. load both versions into dicts  {id: row}             O(n)
  2. added   = ids only in after    (set difference)      O(n)
     removed = ids only in before
     kept    = ids in both          (set intersection)
  3. a kept row is "modified" if any field differs        O(n)
So the whole diff is linear in the number of rows, not quadratic.
"""

from __future__ import annotations

import sqlite3


def table_names(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name")]


def rows_by_id(conn: sqlite3.Connection, table: str) -> dict:
    cursor = conn.execute(f'SELECT * FROM "{table}"')
    columns = [c[0] for c in cursor.description]
    return {row[0]: dict(zip(columns, row)) for row in cursor}  # id is the first column


def diff_worlds(before: sqlite3.Connection, after: sqlite3.Connection) -> dict:
    """
    Returns only tables that changed:
      {table: {"added": [row], "removed": [row],
               "modified": [{"id", "before", "after", "changed_fields"}]}}
    """
    changes = {}
    for table in table_names(before):
        old, new = rows_by_id(before, table), rows_by_id(after, table)
        added = [new[i] for i in sorted(new.keys() - old.keys())]
        removed = [old[i] for i in sorted(old.keys() - new.keys())]
        modified = []
        for i in sorted(old.keys() & new.keys()):
            if old[i] != new[i]:
                fields = [f for f in old[i] if old[i][f] != new[i][f]]
                modified.append({"id": i, "before": old[i], "after": new[i],
                                 "changed_fields": fields})
        if added or removed or modified:
            changes[table] = {"added": added, "removed": removed, "modified": modified}
    return changes
