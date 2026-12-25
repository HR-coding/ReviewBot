"""Token usage and cost per review (`reviewer/agent/usage.py`)."""

import asyncio
from types import SimpleNamespace

import pytest
from google.genai import types

from reviewer.agent.usage import TokenUsage, record_usage, track_usage


def metadata(prompt: int = 0, output: int = 0, thinking: int = 0, tool_prompt: int = 0):
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt,
        candidates_token_count=output,
        thoughts_token_count=thinking,
        tool_use_prompt_token_count=tool_prompt,
    )


def response(meta=None) -> SimpleNamespace:
    return SimpleNamespace(usage_metadata=meta)


class TestTokenUsage:
    def test_adds_every_kind_of_token(self):
        usage = TokenUsage()
        usage.add(metadata(prompt=1000, output=200, thinking=300, tool_prompt=50))
        usage.add(metadata(prompt=500, output=100))

        assert usage == TokenUsage(calls=2, input_tokens=1550, output_tokens=300, thinking_tokens=300)
        assert usage.total_tokens == 2150

    def test_a_call_without_counts_is_still_a_call(self):
        usage = TokenUsage()
        usage.add(None)
        usage.add(types.GenerateContentResponseUsageMetadata())

        assert usage == TokenUsage(calls=2)

    def test_cost_bills_thinking_as_output(self):
        usage = TokenUsage(calls=1, input_tokens=1_000_000, output_tokens=100_000, thinking_tokens=100_000)

        # 1M input at $0.30 + 0.2M output at $2.50
        assert usage.cost_usd(0.30, 2.50) == pytest.approx(0.30 + 0.50)

    def test_cost_defaults_to_the_settings_prices(self, monkeypatch):
        from reviewer.agent import usage as module

        monkeypatch.setattr(module.settings, "gemini_input_price_per_mtok", 1.0)
        monkeypatch.setattr(module.settings, "gemini_output_price_per_mtok", 10.0)

        assert TokenUsage(input_tokens=2_000_000, output_tokens=1_000_000).cost_usd() == pytest.approx(12.0)

    def test_json_round_trip(self):
        usage = TokenUsage(calls=3, input_tokens=10, output_tokens=20, thinking_tokens=30)

        assert TokenUsage.from_json(usage.to_json()) == usage


class TestTracking:
    def test_outside_a_tracker_nothing_is_recorded(self):
        record_usage(response(metadata(prompt=10)))  # must not fail

        with track_usage() as usage:
            pass
        assert usage == TokenUsage()

    def test_records_the_calls_made_inside(self):
        with track_usage() as usage:
            record_usage(response(metadata(prompt=10, output=5)))
            record_usage(response(metadata(prompt=20)))
        record_usage(response(metadata(prompt=1000)))  # after the block: not counted

        assert usage == TokenUsage(calls=2, input_tokens=30, output_tokens=5)

    def test_a_response_without_usage_metadata_counts_one_call(self):
        with track_usage() as usage:
            record_usage(SimpleNamespace(text="no metadata"))

        assert usage == TokenUsage(calls=1)

    def test_a_nested_tracker_counts_separately(self):
        with track_usage() as outer:
            record_usage(response(metadata(prompt=1)))
            with track_usage() as inner:
                record_usage(response(metadata(prompt=10)))
            record_usage(response(metadata(prompt=100)))

        assert inner.input_tokens == 10
        assert outer.input_tokens == 101

    @pytest.mark.anyio
    async def test_concurrent_reviews_do_not_mix(self):
        async def review(tokens: int) -> TokenUsage:
            with track_usage() as usage:
                for _ in range(3):
                    await asyncio.sleep(0)  # let the other review run in between
                    record_usage(response(metadata(prompt=tokens)))
            return usage

        a, b = await asyncio.gather(review(1), review(100))

        assert (a.calls, a.input_tokens) == (3, 3)
        assert (b.calls, b.input_tokens) == (3, 300)

    @pytest.mark.anyio
    async def test_tasks_started_by_a_review_count_for_it(self):
        async def call() -> None:
            record_usage(response(metadata(output=7)))

        with track_usage() as usage:
            await asyncio.gather(call(), asyncio.create_task(call()))

        assert usage == TokenUsage(calls=2, output_tokens=14)
