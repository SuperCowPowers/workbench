"""Model families can use the same tool loop without invoking a live SDK."""

from types import SimpleNamespace


from workbench.agent import bosco, claude
from workbench.agent.model_api import Block, Reply


def test_new_adapter_uses_bosco_tool_loop(monkeypatch):
    requests = []
    replies = iter(
        [
            Reply([Block("tool_use", id="1", name="lookup", input={"x": 2})], "tool_use", {"input": 9}, 0.01),
            Reply([Block("text", text="done")], "end_turn", {"output": 3}, 0.02),
        ]
    )

    def send(**request):
        requests.append(request)
        return next(replies)

    adapter = SimpleNamespace(send=send, label="Test", fallback=None)
    monkeypatch.setitem(bosco.MODELS, "test", adapter)
    monkeypatch.setattr(bosco, "_model", lambda: "test")
    monkeypatch.setattr(bosco, "_history", [{"role": "user", "content": "lookup"}])
    monkeypatch.setattr(bosco, "_system_prompt", lambda: "system")
    monkeypatch.setattr(bosco, "dispatch", lambda name, args, ns: str(args["x"]))
    monkeypatch.setattr(bosco.bosco, "usage", dict.fromkeys(bosco.bosco.usage, 0))
    bosco._run_turn({})
    assert len(requests) == 2
    assert requests[1]["history"][-1]["content"] == [{"type": "tool_result", "tool_use_id": "1", "content": "2"}]
    assert bosco.bosco.usage["cost_usd"] == 0.03
    assert bosco.bosco.usage["calls"] == 2
    assert bosco._reply_text(bosco._history) == "done"


def test_claude_replays_signed_reasoning_and_preserves_tool_pair():
    reasoning = SimpleNamespace(type="thinking", signature="signed")
    call = Block("tool_use", id="1", name="lookup", input={"x": 2})
    result = {"type": "tool_result", "tool_use_id": "1", "content": "2"}
    history = [
        {"role": "assistant", "content": [claude._decode(reasoning), call]},
        {"role": "user", "content": [result]},
    ]
    sent = claude._cached_messages(history)
    assert sent[0]["content"][0] is reasoning
    assert sent[0]["content"][1]["id"] == sent[1]["content"][0]["tool_use_id"]
    assert sent[1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in result
