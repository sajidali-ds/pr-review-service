import math
from typing import Protocol


class TokenCounter(Protocol):
    """Anything with a count() method works. The chunker never knows which one it got."""

    def count(self, text: str) -> int: ...


class EstimatingTokenCounter:
    """Estimate tokens from character count. Code averages roughly 3-4 characters per token,
    so dividing by 3 slightly over-counts, which is the safe direction for a budget.
    We use a conservative character-based estimate because hosted model tokenizers vary."""

    def __init__(self, chars_per_token: float = 3.0) -> None:
        self._chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        return math.ceil(len(text) / self._chars_per_token) if text else 0
