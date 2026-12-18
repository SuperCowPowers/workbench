"""Bosco's model boundary. Only adapters import model SDKs or build wire requests."""

from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass(frozen=True)
class Block:
    """Portable assistant content. Opaque reasoning is only replayed by its originating adapter."""

    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict | None = None
    opaque: object = None


@dataclass(frozen=True)
class Decline:
    category: str | None
    explanation: str | None


@dataclass(frozen=True)
class Reply:
    content: list[Block]
    stop_reason: str
    counts: dict[str, int]
    cost_usd: float
    stop_details: Decline | None = None


class Adapter(Protocol):
    """Map Bosco's history and tool schemas to a model family on the active account route.

    History contains user strings, assistant Blocks and user lists of tool_result
    dictionaries keyed by tool_use_id. Counts use input, output, cache_read and
    cache_write. Normalize tool requests, truncation and declines to tool_use,
    max_tokens and refusal respectively. Never silently change account routes.
    """

    label: str
    fallback: str | None

    def send(
        self,
        *,
        model: str,
        system: str,
        history: list,
        tools: list,
        effort: str,
        max_tokens: int,
        on_phase: Callable,
    ) -> Reply: ...
