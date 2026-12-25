"""Token usage and cost of the model calls made while a review runs.

Every Gemini call goes through `generate()` (nodes.py), which adds the
response's `usage_metadata` to the tracker of the current review, if there is
one. A review opens a tracker with `track_usage()`; the tracker is held in a
ContextVar, so the calls of two reviews running at the same time never mix
(each asyncio task sees its own context, and the tasks a review starts share
its tracker).

Cost uses the prices in settings (USD per million tokens). Thinking tokens are
billed as output. Implicitly cached input is billed at the full input price, so
the cost is an upper bound.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass

from google.genai import types

from reviewer.config import settings


@dataclass
class TokenUsage:
    calls: int = 0
    input_tokens: int = 0  # the prompt, tool results included
    output_tokens: int = 0  # the answer, without thinking
    thinking_tokens: int = 0

    def add(self, metadata: types.GenerateContentResponseUsageMetadata | None) -> None:
        self.calls += 1
        if metadata is None:
            return
        self.input_tokens += (metadata.prompt_token_count or 0) + (metadata.tool_use_prompt_token_count or 0)
        self.output_tokens += metadata.candidates_token_count or 0
        self.thinking_tokens += metadata.thoughts_token_count or 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thinking_tokens

    def cost_usd(self, input_price: float | None = None, output_price: float | None = None) -> float:
        """USD at the given prices per million tokens (default: the settings')."""
        inp = settings.gemini_input_price_per_mtok if input_price is None else input_price
        out = settings.gemini_output_price_per_mtok if output_price is None else output_price
        return (self.input_tokens * inp + (self.output_tokens + self.thinking_tokens) * out) / 1_000_000

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "TokenUsage":
        return cls(**{k: int(data.get(k, 0)) for k in ("calls", "input_tokens", "output_tokens", "thinking_tokens")})

    def describe(self) -> str:
        return (
            f"{self.calls} model calls, {self.input_tokens:,} input + {self.output_tokens:,} output"
            f" + {self.thinking_tokens:,} thinking tokens, ${self.cost_usd():.5f}"
        )


_current: ContextVar[TokenUsage | None] = ContextVar("review_token_usage", default=None)


@contextmanager
def track_usage() -> Iterator[TokenUsage]:
    """Count the model calls made inside the block (nested blocks count separately)."""
    usage = TokenUsage()
    token = _current.set(usage)
    try:
        yield usage
    finally:
        _current.reset(token)


def record_usage(response: object) -> None:
    """Add one response (its `usage_metadata`) to the current tracker; does nothing outside `track_usage()`."""
    usage = _current.get()
    if usage is not None:
        usage.add(getattr(response, "usage_metadata", None))
