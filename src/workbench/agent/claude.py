"""Claude Messages adapter. Workbench's existing transport selects Bedrock, local or trial."""

from workbench.agent.model_api import Block, Decline, Reply
from workbench.utils.llm_utils import BEDROCK_PRICE_FACTOR, llm_provider, message_stream, model_id

# USD per token by model (Anthropic list pricing; Bedrock adds BEDROCK_PRICE_FACTOR),
# and the models BOSCO_MODEL accepts. Cache write is the 1.25x (5-minute ephemeral) rate we use.
_RATES = {
    "claude-opus-5-5": {"input": 4.0e-6, "output": 20.0e-6, "cache_read": 0.2e-6, "cache_write": 5.0e-6},
    "claude-opus-5": {"input": 5.0e-6, "output": 25.0e-6, "cache_read": 0.5e-6, "cache_write": 6.25e-6},
    "claude-sonnet-5": {"input": 2.0e-6, "output": 10.0e-6, "cache_read": 0.2e-6, "cache_write": 2.5e-6},
}

# A declined turn is retried once on this model, which then serves the rest of that
# turn. Opus 5.5 runs a broader set of safety classifiers than Opus 5, which can
# flag legitimate drug-discovery work.
REFUSAL_FALLBACK = "claude-opus-5"


def _decode(block):
    if block.type == "text":
        return Block("text", text=block.text)
    if block.type == "tool_use":
        return Block("tool_use", id=block.id, name=block.name, input=block.input)
    return Block(block.type, opaque=block)


def _encode(block):
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    return block.opaque


def _cached_messages(history) -> list:
    """History with a cache breakpoint on the newest message.

    Each round of a turn resends tools + system + the whole conversation, so the
    prefix is identical every time. One rolling breakpoint at the end lets all of
    it come back as a cache read instead of being re-billed.

    The last message is always a user message here (a prompt or tool results),
    which is why only those two content shapes need handling.
    """
    if not history:
        return history
    messages = [
        {**m, "content": [_encode(b) for b in m["content"]]} if m["role"] == "assistant" else m for m in history
    ]
    last = messages[-1]
    content = last["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    else:
        content = [dict(block) for block in content]
    content[-1] = {**content[-1], "cache_control": {"type": "ephemeral"}}
    messages[-1] = {**last, "content": content}
    return messages


def _price(usage, model):
    counts = {
        "input": usage.input_tokens,
        "output": usage.output_tokens,
        "cache_read": getattr(usage, "cache_read_input_tokens", 0) or 0,
        "cache_write": getattr(usage, "cache_creation_input_tokens", 0) or 0,
    }
    rates = _RATES[model]
    factor = BEDROCK_PRICE_FACTOR if llm_provider() == "bedrock" else 1.0
    return counts, factor * sum(counts[k] * rates[k] for k in counts)


class Claude:
    label = "Claude"
    fallback = REFUSAL_FALLBACK

    def send(self, *, model, system, history, tools, effort, max_tokens, on_phase):
        response = message_stream(
            on_phase=on_phase,
            model=model_id(model),
            max_tokens=max_tokens,
            output_config={"effort": effort},
            system=system,
            tools=tools,
            messages=_cached_messages(history),
        )
        counts, cost = _price(response.usage, model)
        details = getattr(response, "stop_details", None)
        decline = Decline(details.category, details.explanation) if details else None
        return Reply([_decode(b) for b in response.content], response.stop_reason, counts, cost, decline)


MODELS = dict.fromkeys(_RATES, Claude())
