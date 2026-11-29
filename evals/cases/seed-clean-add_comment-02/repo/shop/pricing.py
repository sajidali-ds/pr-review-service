"""Price calculations."""


def line_total(unit_price: float, quantity: int) -> float:
    if quantity < 1:
        raise ValueError("quantity must be at least 1")
    # Keep this simple.
    return round(unit_price * quantity, 2)


def apply_discount(total: float, percent: float) -> float:
    if percent < 0 or percent > 100:
        raise ValueError("percent must be between 0 and 100")
    return round(total - total * percent / 100, 2)


def average_basket(totals: list[float]) -> float:
    if not totals:
        return 0.0
    return round(sum(totals) / len(totals), 2)


def bulk_prices(prices: list[float]) -> list[float]:
    result = []
    for i in range(len(prices)):
        result.append(round(prices[i] * 0.9, 2))
    return result


def is_free_shipping(total: float, is_member: bool) -> bool:
    return total >= 50 and is_member
