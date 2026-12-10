"""
Episode isolation.

Each seed's world is generated once per process and cached (the "seed DB").
Every episode then gets its own private in-memory copy made with SQLite's
backup API, so one episode's refunds can never leak into another episode,
and the seed DB stays untouched for the verifier to diff against.
"""

from __future__ import annotations

import hashlib
import sqlite3

from opsforge.world.generator import generate_world

_seed_worlds: dict[tuple[int, int], sqlite3.Connection] = {}


def load_world(seed: int, n_customers: int = 50) -> sqlite3.Connection:
    """The pristine world for this seed. Treat it as read-only: never write to it."""
    key = (seed, n_customers)
    if key not in _seed_worlds:
        conn, _manifest = generate_world(seed, n_customers)
        _seed_worlds[key] = conn
    return _seed_worlds[key]


def world_fingerprint(seed: int, n_customers: int = 50) -> str:
    """
    SHA-256 of the whole world as SQL text. Tasks store this value; if the
    generator ever changes, the fingerprint changes and old tasks are refused
    instead of silently running against a different world.
    """
    dump = "\n".join(load_world(seed, n_customers).iterdump())
    return hashlib.sha256(dump.encode("utf-8")).hexdigest()


def fork(conn: sqlite3.Connection) -> sqlite3.Connection:
    """A private, writable, in-memory copy of `conn`."""
    # check_same_thread=False: an API session may handle its steps on different
    # threads; each copy is still used by only one request at a time.
    copy = sqlite3.connect(":memory:", check_same_thread=False)
    conn.backup(copy)
    copy.execute("PRAGMA foreign_keys = ON")  # a per-connection setting, so set it again
    return copy
