from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.schemas.llm import LLMCallRecord
from app.services.pricing import DEFAULT_PRICES, ModelPrice, PriceBook
from tests.harness import settings

D = Decimal


def call(model="openai/gpt-oss-120b", inp=0, out=0, status="ok") -> LLMCallRecord:
    return LLMCallRecord(
        purpose="review",
        chunk_index=0,
        attempt=1,
        model=model,
        prompt_version="v1",
        input_tokens=inp,
        output_tokens=out,
        status=status,
    )


# ---------- one call ----------


def test_cost_is_tokens_times_price_per_million():
    # GPT-OSS 120B: $0.15 in / $0.60 out per MTok.
    assert PriceBook.default().cost("openai/gpt-oss-120b", 1000, 500) == D("0.00045")


def test_one_full_million_tokens_costs_exactly_the_list_price():
    book = PriceBook.default()
    assert book.cost("openai/gpt-oss-20b", 1_000_000, 0) == D("0.075")
    assert book.cost("openai/gpt-oss-20b", 0, 1_000_000) == D("0.30")


def test_costs_are_exact_decimals_not_floats():
    # 0.1 + 0.2 style drift would show up here
    book = PriceBook({"m": ModelPrice(input_per_mtok=D("0.10"), output_per_mtok=D("0.50"))})
    assert book.cost("m", 3, 0) + book.cost("m", 7, 0) == book.cost("m", 10, 0) == D("0.000001")


def test_zero_tokens_cost_nothing():
    assert PriceBook.default().cost("openai/gpt-oss-120b", 0, 0) == 0


def test_every_default_model_has_a_price_in_both_directions():
    for model, price in DEFAULT_PRICES.items():
        assert price.input_per_mtok > 0 and price.output_per_mtok > price.input_per_mtok, model


# ---------- optional provider-specific long-prompt tiers remain supported ----------


def test_long_prompt_tier_is_decided_per_call_not_per_review():
    book = PriceBook(
        {
            "m": ModelPrice(
                input_per_mtok=D("0.10"),
                output_per_mtok=D("0.50"),
                long_prompt_threshold=100_000,
                long_input_per_mtok=D("0.50"),
                long_output_per_mtok=D("2.50"),
            )
        }
    )
    at_limit = book.cost("m", 100_000, 1_000)
    over = book.cost("m", 100_001, 1_000)
    assert at_limit == D("0.0105")
    assert over == (D(100_001) * D("0.50") + D(1_000) * D("2.50")) / 1_000_000
    result = book.cost_of_calls([call("m", 100_000, 0), call("m", 100_000, 0)])
    assert result.total == D("0.020000")


def test_half_specified_long_prompt_pricing_is_rejected():
    with pytest.raises(ValidationError, match="all of the long_"):
        ModelPrice(input_per_mtok=1, output_per_mtok=2, long_prompt_threshold=10)


def test_negative_prices_are_rejected():
    with pytest.raises(ValidationError, match="negative"):
        ModelPrice(input_per_mtok=-1, output_per_mtok=2)


# ---------- finding the price of the model the API reports ----------


@pytest.mark.parametrize("reported", ["openai/gpt-oss-120b-20261001", "openai/gpt-oss-120b-latest"])
def test_dated_snapshot_ids_use_the_alias_price(reported):
    assert PriceBook.default().price_for(reported) == DEFAULT_PRICES["openai/gpt-oss-120b"]


@pytest.mark.parametrize(
    "reported", ["openai/gpt-oss-120b-turbo", "openai/gpt-oss-120b0", "groq-sonnet-5", "gpt-x", ""]
)
def test_anything_that_is_not_a_snapshot_of_a_known_model_is_unpriced(reported):
    assert PriceBook.default().price_for(reported) is None
    assert PriceBook.default().cost(reported, 1000, 1000) is None


# ---------- many calls ----------


def test_total_is_the_sum_of_calls_rounded_to_a_micro_dollar():
    result = PriceBook.default().cost_of_calls(
        [call(inp=1000, out=500), call(inp=2000, out=100), call("openai/gpt-oss-20b", 10, 10)]
    )
    # 0.00045 + 0.00036 + 0.00000375, rounded to a micro-dollar.
    assert result.total == D("0.000814")
    assert result.per_model == {
        "openai/gpt-oss-120b": D("0.00081"),
        "openai/gpt-oss-20b": D("0.00000375"),
    }
    assert result.complete


def test_rounding_is_half_up_at_six_decimals():
    book = PriceBook({"m": ModelPrice(input_per_mtok=D("0.5"), output_per_mtok=D(0))})
    assert book.cost_of_calls([call("m", 1, 0)]).total == D("0.000001")  # 0.0000005 -> up
    assert book.cost_of_calls([call("m", 1, 0)] * 2).total == D("0.000001")  # exactly 1e-6


def test_a_call_that_failed_before_the_api_answered_is_free_even_for_an_unknown_model():
    failed = call("unknown", 0, 0, status="error")
    result = PriceBook.default().cost_of_calls([failed, call(inp=1000)])
    assert result.complete and result.total == D("0.000150")


def test_no_calls_at_all_cost_zero():
    # e.g. every chunk was answered from the cache
    result = PriceBook.default().cost_of_calls([])
    assert result.total == D("0.000000") and result.complete


def test_an_unpriced_model_makes_the_total_unknown_instead_of_a_wrong_number():
    result = PriceBook.default().cost_of_calls([call(inp=1000), call("mystery", 1000, 1000)])
    assert result.total is None
    assert result.unpriced_models == {"mystery"} and not result.complete
    assert result.per_model == {"openai/gpt-oss-120b": D("0.00015")}  # what IS known stays visible


# ---------- configuration ----------


def test_model_prices_setting_adds_and_overrides_models():
    cfg = settings(
        model_prices={
            "my-model": {"input_per_mtok": 3, "output_per_mtok": 15},
            "openai/gpt-oss-120b": {"input_per_mtok": 1, "output_per_mtok": 1},  # negotiated rate
        }
    )
    book = PriceBook.from_overrides(cfg.model_prices)
    assert book.cost("my-model", 1_000_000, 1_000_000) == D(18)
    assert book.cost("openai/gpt-oss-120b", 1_000_000, 0) == D(1)
    assert book.cost("openai/gpt-oss-20b", 1_000_000, 0) == D("0.075")  # untouched


def test_model_prices_can_come_from_a_json_environment_variable(monkeypatch):
    monkeypatch.setenv(
        "MODEL_PRICES", '{"my-model": {"input_per_mtok": 2.5, "output_per_mtok": 12.5}}'
    )
    cfg = settings()
    assert cfg.model_prices["my-model"].input_per_mtok == D("2.5")
