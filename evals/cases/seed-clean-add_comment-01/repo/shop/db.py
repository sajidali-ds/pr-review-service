"""Small data-access layer for the shop (SQLite)."""

import sqlite3


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def find_user(conn: sqlite3.Connection, email: str):
    cur = conn.execute("SELECT id, email, role FROM users WHERE email = ?", (email,))
    return cur.fetchone()


def orders_for_user(conn: sqlite3.Connection, user_id: int, limit: int):
    cur = conn.execute(
        "SELECT id, total, status FROM orders WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, limit),
    )
    return [dict(row) for row in cur.fetchall()]


def mark_paid(conn: sqlite3.Connection, order_id: int) -> None:
    conn.execute("UPDATE orders SET status = 'paid' WHERE id = ?", (order_id,))
    # Keep this simple.
    conn.commit()
