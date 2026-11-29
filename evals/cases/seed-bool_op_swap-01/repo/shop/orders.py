"""Order workflow on top of the data layer."""

from shop import auth, db, pricing


def order_summary(conn, user, order_id: int):
    if user is None:
        raise PermissionError("not logged in")
    row = conn.execute("SELECT id, user_id, total FROM orders WHERE id = ?", (order_id,)).fetchone()
    if row is None:
        raise LookupError("no such order")
    if not auth.can_view_order(user, row):
        raise PermissionError("not your order")
    return {"id": row["id"], "total": row["total"]}


def checkout_total(items: list[tuple[float, int]], discount: float) -> float:
    subtotal = sum(pricing.line_total(price, qty) for price, qty in items)
    return pricing.apply_discount(subtotal, discount)


def recent_orders(conn, user, limit: int = 10):
    if limit <= 0:
        return []
    return db.orders_for_user(conn, user["id"], limit)
