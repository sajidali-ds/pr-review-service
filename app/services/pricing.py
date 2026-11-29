"""What a model call costs. Prices are USD per million tokens (MTok).

Groq prices are model-specific and may change. Override or add
models without a code change with MODEL_PRICES, a JSON object, e.g.

    MODEL_PRICES='{"my-model": {"input_per_mtok": 3, "output_per_mtok": 15}}'

A model with no known price is NOT costed as $0: its cost is None ("unknown"), so a missing
price shows up as a gap instead of silently under-reporting spend.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, model_validator

from app.schemas.llm import LLMCallRecord

MTOK = Decimal(1_000_000)
MICRO_USD = Decimal("0.000001")  # costs are stored to 1e-6 USD

# The API reports snapshot ids such as "openai/gpt-oss-120b-20261001" for the alias
# "openai/gpt-oss-120b". Only that exact suffix shape counts as the same model.
_SNAPSHOT = re.compile(r"^(?P<base>.+?)(-\d{8}|-latest)?$")


class ModelPrice(BaseModel):
    input_per_mtok: Decimal
    output_per_mtok: Decimal
    # Some models charge more when ONE prompt is longer than a threshold.
    # Each call is priced on its own, by its own input size.
    long_prompt_threshold: int | None = None
    long_input_per_mtok: Decimal | None = None
    long_output_per_mtok: Decimal | None = None

    @model_validator(mode="after")
    def _long_prompt_fields_go_together(self) -> "ModelPrice":
        long_fields = (
            self.long_prompt_threshold,
            self.long_input_per_mtok,
            self.long_output_per_mtok,
        )
        if any(f is not None for f in long_fields) and any(f is None for f in long_fields):
            raise ValueError("set all of the long_* price fields, or none of them")
        if any(p < 0 for p in (self.input_per_mtok, self.output_per_mtok)):
            raise ValueError("prices cannot be negative")
        return self

    def cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        """Exact (unrounded) cost of one call."""
        inp, out = self.input_per_mtok, self.output_per_mtok
        if self.long_prompt_threshold is not None and input_tokens > self.long_prompt_threshold:
            inp, out = self.long_input_per_mtok, self.long_output_per_mtok  # type: ignore[assignment]
        return (Decimal(input_tokens) * inp + Decimal(output_tokens) * out) / MTOK


DEFAULT_PRICES: dict[str, ModelPrice] = {
    # Groq's published developer pricing; re-check before production cost commitments.
    "openai/gpt-oss-120b": ModelPrice(
        input_per_mtok=Decimal("0.15"), output_per_mtok=Decimal("0.60")
    ),
    "openai/gpt-oss-20b": ModelPrice(
        input_per_mtok=Decimal("0.075"), output_per_mtok=Decimal("0.30")
    ),
}


@dataclass
class CostResult:
    """The cost of a set of calls. `total` is None when any call that used tokens ran on a
    model without a price (a partial sum would be a wrong number that looks right)."""

    total: Decimal | None
    per_model: dict[str, Decimal] = field(default_factory=dict)  # priced models only
    unpriced_models: set[str] = field(default_factory=set)

    @property
    def complete(self) -> bool:
        return not self.unpriced_models


class PriceBook:
    def __init__(self, prices: Mapping[str, ModelPrice]) -> None:
        self._prices = dict(prices)

    @classmethod
    def default(cls) -> "PriceBook":
        return cls(DEFAULT_PRICES)

    @classmethod
    def from_overrides(cls, overrides: Mapping[str, ModelPrice] | None) -> "PriceBook":
        return cls({**DEFAULT_PRICES, **(overrides or {})})

    def price_for(self, model: str) -> ModelPrice | None:
        if model in self._prices:
            return self._prices[model]
        match = _SNAPSHOT.match(model)
        return self._prices.get(match["base"]) if match else None

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> Decimal | None:
        """Cost of ONE call in USD, or None if the model has no known price."""
        price = self.price_for(model)
        if price is None:
            return None
        return price.cost(input_tokens, output_tokens)

    def cost_of_calls(self, calls: Iterable[LLMCallRecord]) -> CostResult:
        total = Decimal(0)
        per_model: dict[str, Decimal] = {}
        unpriced: set[str] = set()
        for call in calls:
            if call.input_tokens == 0 and call.output_tokens == 0:
                continue  # failed before the API answered: nothing was billed
            cost = self.cost(call.model, call.input_tokens, call.output_tokens)
            if cost is None:
                unpriced.add(call.model)
                continue
            total += cost
            per_model[call.model] = per_model.get(call.model, Decimal(0)) + cost
        return CostResult(
            total=None if unpriced else quantize(total),
            per_model=per_model,
            unpriced_models=unpriced,
        )


def quantize(value: Decimal) -> Decimal:
    return value.quantize(MICRO_USD, rounding=ROUND_HALF_UP)
