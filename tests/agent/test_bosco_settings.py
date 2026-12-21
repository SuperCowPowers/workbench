"""Bosco's model and effort come from the user's Workbench config, and a saved change applies at once."""

import json
from types import SimpleNamespace

import pytest

from workbench.agent import bosco as bosco_mod, claude
from workbench.utils.config_manager import ConfigManager

SONNET = "claude-sonnet-5"
USAGE = SimpleNamespace(input_tokens=1000, output_tokens=100)


@pytest.fixture
def config(monkeypatch):
    """The ConfigManager singleton holding an empty config."""
    settings = {}
    monkeypatch.setattr(ConfigManager(), "config", settings)
    return settings


@pytest.fixture
def fresh_usage(monkeypatch):
    """Zeroed session totals, restored afterwards."""
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "calls": 0, "cost_usd": 0.0}
    monkeypatch.setattr(bosco_mod.bosco, "usage", usage)
    return usage


def test_defaults_with_nothing_configured(config):
    assert bosco_mod._model() == bosco_mod.CLAUDE_MODELS[0]
    assert bosco_mod._effort() == bosco_mod.DEFAULT_EFFORT


def test_config_sets_model_and_effort(config):
    config.update({"BOSCO_MODEL": SONNET, "BOSCO_EFFORT": "low"})
    assert bosco_mod._model() == SONNET
    assert bosco_mod._effort() == "low"


@pytest.mark.parametrize("model", ["claude-opus-99", "", None])
def test_unknown_model_falls_back(config, model):
    config["BOSCO_MODEL"] = model
    assert bosco_mod._model() == bosco_mod.CLAUDE_MODELS[0]


@pytest.mark.parametrize("effort", ["turbo", "", None])
def test_unknown_effort_falls_back(config, effort):
    config["BOSCO_EFFORT"] = effort
    assert bosco_mod._effort() == bosco_mod.DEFAULT_EFFORT


def test_every_effort_level_is_accepted(config):
    for level in bosco_mod.EFFORT_LEVELS:
        config["BOSCO_EFFORT"] = level
        assert bosco_mod._effort() == level


def test_default_and_fallback_models_have_a_rate(config):
    """An unpriced model would raise a KeyError in cost tracking on every turn it runs."""
    assert bosco_mod.CLAUDE_MODELS[0] in claude._RATES
    assert claude.REFUSAL_FALLBACK in claude._RATES


@pytest.mark.parametrize(
    "provider, factor", [("anthropic", 1.0), ("trial", 1.0), ("bedrock", claude.BEDROCK_PRICE_FACTOR)]
)
def test_usage_is_priced_at_the_model_and_provider_that_ran(fresh_usage, monkeypatch, provider, factor):
    monkeypatch.setattr(claude, "llm_provider", lambda: provider)
    counts, cost = claude._price(USAGE, SONNET)
    bosco_mod._track_usage(bosco_mod.Reply([], "end_turn", counts, cost))
    rates = claude._RATES[SONNET]
    assert fresh_usage["cost_usd"] == round(factor * (1000 * rates["input"] + 100 * rates["output"]), 4)


def test_turn_sends_the_configured_settings(config, fresh_usage, monkeypatch):
    config.update({"BOSCO_MODEL": SONNET, "BOSCO_EFFORT": "low"})
    sent = {}

    def stream(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(usage=USAGE, content=[], stop_reason="end_turn")

    monkeypatch.setattr(claude, "message_stream", stream)
    monkeypatch.setattr(claude, "model_id", lambda name: f"profile.{name}")
    monkeypatch.setattr(bosco_mod, "_history", [{"role": "user", "content": "hi"}])
    monkeypatch.setattr(bosco_mod, "_system_prompt", lambda: "system")

    bosco_mod._run_turn({})
    assert sent["model"] == f"profile.{SONNET}"
    assert sent["output_config"] == {"effort": "low"}


def test_saved_change_applies_now_and_reaches_the_file(tmp_path, config, monkeypatch):
    site = tmp_path / "site.json"
    site.write_text('{"WORKBENCH_BUCKET": "bucket"}', encoding="utf-8")
    cm = ConfigManager()
    monkeypatch.setattr(cm, "site_config_path", str(site))
    monkeypatch.setattr(cm, "using_default_config", False)

    cm.save_config("BOSCO_MODEL", SONNET)
    cm.save_config("BOSCO_EFFORT", "low")

    assert bosco_mod._model() == SONNET
    assert bosco_mod._effort() == "low"
    assert json.loads(site.read_text(encoding="utf-8")) == {
        "WORKBENCH_BUCKET": "bucket",
        "BOSCO_MODEL": SONNET,
        "BOSCO_EFFORT": "low",
    }


def test_status_shows_both_settings(config, capsys):
    config.update({"BOSCO_MODEL": SONNET, "BOSCO_EFFORT": "low"})
    bosco_mod.bosco()
    output = capsys.readouterr().out
    assert f"model={SONNET}" in output
    assert "effort=low" in output


@pytest.fixture
def personal(config, monkeypatch, tmp_path):
    path = tmp_path / "settings.json"
    config.update(BOSCO_MODEL="claude-opus-5", BOSCO_EFFORT="high", OTHER="untouched")
    path.write_text(json.dumps(config))
    monkeypatch.setattr(ConfigManager(), "site_config_path", str(path))
    monkeypatch.setattr(ConfigManager(), "using_default_config", False)
    monkeypatch.setattr(bosco_mod, "_session_model", None)
    monkeypatch.setattr(bosco_mod, "_fast", False)
    monkeypatch.setattr(bosco_mod, "llm_provider", lambda: "anthropic")
    return path


def test_session_switch_and_fast_mode_are_independent(personal):
    original = personal.read_text()
    settings = bosco_mod.bosco.settings
    bosco_mod.dispatch("model_settings", {"action": "switch", "model": SONNET}, {})
    assert bosco_mod._model() == SONNET
    assert "effort=low" in settings("fast_on")
    settings("fast_on")
    assert bosco_mod._model() == SONNET
    settings("reset")
    assert bosco_mod._model() == "claude-opus-5"
    assert bosco_mod._effort() == "low"
    assert "effort=high" in settings("fast_off")
    assert personal.read_text() == original


def test_save_current_model_only(personal):
    settings = bosco_mod.bosco.settings
    settings("switch", SONNET)
    settings("fast_on")
    settings("save")
    assert json.loads(personal.read_text()) == dict(BOSCO_MODEL=SONNET, BOSCO_EFFORT="high", OTHER="untouched")
    assert bosco_mod._session_model is None
    assert bosco_mod._model() == SONNET
    assert bosco_mod._effort() == "low"
    assert "default=claude-opus-5" in settings("save", "claude-opus-5")


def test_local_list_and_invalid_switch(personal, monkeypatch):
    settings = bosco_mod.bosco.settings
    assert SONNET in settings("list")
    assert "openai." not in settings("list")
    assert "No change" in settings("switch", "missing")
    assert "No change" in settings("switch", bosco_mod.openai.ASTRA)
    assert bosco_mod._model() == "claude-opus-5"
    monkeypatch.setattr(ConfigManager(), "using_default_config", True)
    assert "No default saved" in settings("save", SONNET)
    assert bosco_mod._model() == "claude-opus-5"


def test_bedrock_gpt_settings_check_privacy_before_switch(personal, monkeypatch):
    from workbench.core.cloud_platform.aws import aws_account_clamp

    settings = bosco_mod.bosco.settings
    monkeypatch.setattr(bosco_mod, "llm_provider", lambda: "bedrock")
    monkeypatch.setattr(aws_account_clamp, "AWSAccountClamp", lambda: object())
    monkeypatch.setattr(
        bosco_mod,
        "bedrock_client",
        lambda: SimpleNamespace(get_inference_profile=lambda **kwargs: {"status": "ACTIVE"}),
    )

    def check(clamp, profile):
        if profile == bosco_mod.openai.PROFILE:
            raise RuntimeError("ZDR unavailable")
        assert profile == "us." + bosco_mod.openai.ASTRA

    monkeypatch.setattr(bosco_mod.openai, "check_access", check)
    listing = bosco_mod.dispatch("model_settings", {"action": "list"}, {})
    assert "openai.gpt-5.5: unavailable" in listing
    assert "openai.gpt-6.3-astra: profile active" in listing
    assert "ZDR unavailable" in settings("save", bosco_mod.openai.MODEL)
    assert bosco_mod._model() == "claude-opus-5"
    settings("switch", "us." + bosco_mod.openai.ASTRA)
    assert bosco_mod._model() == bosco_mod.openai.ASTRA
    assert json.loads(personal.read_text())["BOSCO_MODEL"] == "claude-opus-5"


def test_failed_save_restores_default(personal):
    personal.write_text("invalid json")
    result = bosco_mod.bosco.settings("save", SONNET)
    assert "Default not saved" in result
    assert bosco_mod._model() == "claude-opus-5"


def test_denied_checks_identify_operation_and_block_switch(personal, monkeypatch):
    from unittest.mock import Mock
    from botocore.exceptions import ClientError
    from workbench.core.cloud_platform.aws import aws_account_clamp

    monkeypatch.setattr(bosco_mod, "llm_provider", lambda: "bedrock")
    monkeypatch.setattr(aws_account_clamp, "AWSAccountClamp", lambda: object())
    client = Mock()
    client.get_inference_profile.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "private role ARN"}}, "GetInferenceProfile"
    )
    monkeypatch.setattr(bosco_mod, "bedrock_client", lambda: client)
    monkeypatch.setattr(bosco_mod.openai, "bedrock_client", lambda: client)
    client.get_account_data_retention.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "private role ARN"}}, "GetAccountDataRetention"
    )
    settings = bosco_mod.bosco.settings
    listing = settings("list")
    assert "bedrock:GetInferenceProfile (AccessDeniedException)" in listing
    assert "bedrock:GetAccountDataRetention (AccessDeniedException)" in listing
    assert "private role ARN" not in listing
    assert "No change made" in settings("switch", SONNET)
    assert "No change made" in settings("switch", bosco_mod.openai.ASTRA)
    assert bosco_mod._model() == "claude-opus-5"
