"""Bosco: the Workbench ML agent.

Runs Bosco in the REPL with tools that execute against the user's live
session. Anything typed that isn't valid Python is routed here:

    what pxr models do we have?           # auto-routed
    bosco what models do we have          # explicit, for text that IS valid Python
"""

import re
import ast
import codeop
import builtins
import logging
from contextlib import contextmanager

from botocore.exceptions import ClientError

# Workbench Imports
from workbench.utils.repl_utils import colors, cprint, Spinner, render_markdown
from workbench.utils.log_utils import log_level
from workbench.agent import claude, openai
from workbench.agent.model_api import Adapter, Reply
from workbench.utils.llm_utils import CLAUDE_MODELS, bedrock_client, llm_provider, model_id
from workbench.utils.config_manager import ConfigManager
from workbench.utils.job_tracker import job_updates
from workbench.utils.sso_utils import with_sso_renewal
from workbench.utils import bosco_utils
from workbench.agent.tools import (
    TOOL_SCHEMAS,
    dispatch,
    guide_index,
    general_guide,
    egress_text,
    cache_text,
    mode_text,
    workspace_text,
    provider_egress_text,
    personality_text,
    DEFAULT_PERSONALITY,
)

log = logging.getLogger("workbench")

# httpx logs every request line at INFO, which buries Bosco's replies.
logging.getLogger("httpx").setLevel(logging.WARNING)

# The Anthropic SDK logs "Retrying request ..." at INFO before each transient
# backoff. Reflect that in the spinner instead of the terminal: the user sees the
# wait is a retry rather than a hang, and the raw line stays off the root handler
# (propagate off). Retries still happen; we just narrate them in one place.
_active_spinner = None


class _RetryNotifier(logging.Handler):
    def emit(self, record):
        if _active_spinner is not None and "Retrying" in record.getMessage():
            # Only the word is red; the trailing code restores the spinner's own color.
            _active_spinner.message = f"🐶  Bosco is {colors['red']}waiting{colors[_active_spinner.color]}:"


_anthropic_log = logging.getLogger("anthropic")
_anthropic_log.setLevel(logging.INFO)
_anthropic_log.propagate = False
_anthropic_log.handlers = [_RetryNotifier()]

# Per round, covering thinking as well as the reply. Bedrock reserves this much of the
# account's tokens-per-minute quota at the start of each request, so keep it modest.
MAX_TOKENS = 32000
MAX_TOOL_ROUNDS = 25  # bounds a single turn, not the conversation

# Per-user knobs in the Workbench config, read every round so a saved change applies at once.
MODEL_KEY = "BOSCO_MODEL"
EFFORT_KEY = "BOSCO_EFFORT"

# How hard the model works per turn -- thinking depth and total token spend, not reply
# length. Higher costs latency: on a moderate question Opus 5 ran low/medium/high in ~14/17/23s.
# Opus 5.5 thinks more per level, and its medium beats Opus 5's high.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "medium"

# Register approved model families here. Account routing remains independent.
MODELS: dict[str, Adapter] = {**claude.MODELS, **openai.MODELS}
DEFAULT_MODEL = CLAUDE_MODELS[0]

# Content blocks bound to the exact conversation before them (see _trim_history).
_THINKING_BLOCKS = ("thinking", "redacted_thinking")

# Every round of a turn resends the whole conversation, so an unbounded history
# costs quadratically over a session. Roughly 50k tokens.
MAX_HISTORY_CHARS = 200_000

# Spinner wording per streamed content block, so a long turn reads as progress
# rather than one opaque wait. Tool blocks are the model writing the call, not
# running it -- _run_turn's own spinner covers execution.
_PHASES = {"thinking": "thinking", "text": "writing"}
_TOOL_PHASES = {"run_python": "writing code", "read_guide": "checking a guide"}

# One conversation for the whole REPL session, shared by one-shot and chat
_history = []

# In-memory overrides shared by chat and one-shot prompts in this REPL only.
_session_model = None
_fast = False

# This REPL's record of topics and exchanges, saved after every turn as the user's last session
_window = bosco_utils.SessionWindow()

# Tools that keep the session record rather than do the user's work
_BOOKKEEPING_TOOLS = {"read_last_session", "note_topic"}

# The cache-down block, re-probed every turn so a dropped VPN or tunnel shows up mid-session
_cache_note = ""

# The runtime frame lives here; tunable behavior lives in guides/general.md,
# injected below so a human can edit it without touching code.
SYSTEM_PROMPT = """You are Bosco, an ML engineering agent inside the Workbench REPL.
Workbench builds AWS SageMaker model pipelines: DataSource -> FeatureSet -> Model -> Endpoint.

You work in the user's live REPL session. Variables you create stay available to
them afterwards, so use clear names and tell them what you left behind.

For Bosco model choices, session switches, saved defaults or fast mode, use
model_settings. Never persist a change unless the user asks to save it.

## Domain

Workbench users are computational chemists and ML engineers doing small-molecule
drug discovery. The models predict ADMET properties (solubility, permeability,
CYP inhibition, hERG, clearance, plasma protein binding) from chemical structure,
to triage compounds. Toxicity endpoints are liabilities to screen out.

{mode}

{cache}

{workspace}

{general}

## Egress

{provider_egress}

{egress}

## Voice

{personality}

The voice is a surface layer -- it never changes the work. Names, numbers, and
code stay exact, and the answer never gets buried under the act.

Guides available via read_guide:
{guides}

Read the relevant guide before building anything non-trivial, and whenever one
covers what the user is asking about. They are authoritative -- prefer them over
your own assumptions rather than answering from general knowledge."""


def _system_prompt() -> str:
    return SYSTEM_PROMPT.format(
        mode=mode_text(),
        cache=_cache_note,
        workspace=workspace_text(),
        general=general_guide().strip(),
        egress=egress_text(),
        provider_egress=provider_egress_text(),
        personality=personality_text(getattr(bosco, "personality", DEFAULT_PERSONALITY)).strip(),
        guides=guide_index() or "  (none)",
    )


def _model() -> str:
    return _session_model or _default_model()


def _default_model() -> str:
    """The user's configured default, independent of any session override."""
    name = ConfigManager().get_config(MODEL_KEY, DEFAULT_MODEL)
    if gpt := openai.resolve(name):
        return gpt
    if name not in MODELS:
        log.warning(f"Unknown {MODEL_KEY} {name!r}; using {DEFAULT_MODEL!r} ({', '.join(MODELS)})")
        return DEFAULT_MODEL
    return name


def _effort() -> str:
    """The effort for this turn, from the user's config."""
    if _fast:
        return "low"
    level = ConfigManager().get_config(EFFORT_KEY, DEFAULT_EFFORT)
    if level not in EFFORT_LEVELS:
        log.warning(f"Unknown {EFFORT_KEY} {level!r}; using {DEFAULT_EFFORT!r} ({', '.join(EFFORT_LEVELS)})")
        return DEFAULT_EFFORT
    return level


def _model_status() -> str:
    return (
        f"model={_model()}  effort={_effort()}  fast={'on' if _fast else 'off'}  "
        f"default={_default_model()}  session={_session_model or 'default'}"
    )


def _check_model(name: str) -> None:
    """Check the current route without making a billable inference."""
    provider = llm_provider()
    if provider == "none":
        raise ValueError("No LLM provider configured")
    if name in openai.MODELS:
        if provider != "bedrock":
            raise ValueError("GPT requires a connected Workbench AWS account")
        from workbench.core.cloud_platform.aws.aws_account_clamp import AWSAccountClamp

        openai.check_access(AWSAccountClamp(), "us." + name)
    elif provider == "bedrock":
        profile = bedrock_client().get_inference_profile(inferenceProfileIdentifier=model_id(name, provider))
        if profile["status"] != "ACTIVE":
            raise ValueError("Inactive Bedrock inference profile")


def _check_error(exc):
    if isinstance(exc, ClientError):
        return f"bedrock:{exc.operation_name} ({exc.response['Error']['Code']})"
    return str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__


def model_settings(action="status", model=None) -> str:
    """Manage Bosco locally, even when the selected model cannot answer."""
    global _session_model, _fast
    if action == "list":
        route = llm_provider()
        lines = [_model_status(), f"Route: {route}. No inference attempted. Invocation access is unverified."]
        for name in MODELS:
            if route != "bedrock" and name in openai.MODELS:
                continue
            try:
                _check_model(name)
                status = "profile active" if route == "bedrock" else "supported"
            except Exception as exc:
                status = f"unavailable for switching ({_check_error(exc)})"
            lines.append(f"{name}: {status}")
        return "\n".join(lines)
    if action in ("switch", "save"):
        if action == "save" and model is None:
            model = _model()
        name = openai.resolve(model) or model
        if not isinstance(name, str) or name not in MODELS:
            return "Unknown model. Use list to see supported model IDs. No change made."
        try:
            _check_model(name)
        except Exception as exc:
            return f"Could not verify {name}: {_check_error(exc)}. No change made."
        if action == "switch":
            _session_model = name
        else:
            cm = ConfigManager()
            if cm.using_default_config or not cm.site_config_path:
                return "No personal config file. Use switch for this session. No default saved."
            # save_config updates memory before writing the file. Restore it on failure.
            previous = cm.config.copy()
            try:
                cm.save_config(MODEL_KEY, name)
            except Exception as exc:
                cm.config = previous
                return f"Default not saved ({type(exc).__name__}). No change made."
            _session_model = None
    elif action == "reset":
        _session_model = None
    elif action in ("fast_on", "fast_off"):
        _fast = action == "fast_on"
    elif action != "status":
        return "Unknown settings action. No change made."
    return _model_status()


def _text_of(message) -> str:
    return "\n".join(b.text for b in message.content if b.type == "text").strip()


@contextmanager
def _spinner(message: str):
    """Animate while Bosco waits, then erase the line so replies stay clean."""
    global _active_spinner
    spinner = Spinner("lightpurple", message)
    _active_spinner = spinner
    spinner.start()
    try:
        yield spinner
    finally:
        spinner.stop(clear=True)
        _active_spinner = None


def _namespace() -> dict:
    from IPython import get_ipython

    shell = get_ipython()
    return shell.user_ns if shell else globals()


def _history_chars() -> int:
    return sum(len(str(m["content"])) for m in _history)


def _without_thinking(message: dict) -> dict:
    """The message minus its thinking blocks (prompt strings and tool results have none)."""
    if isinstance(message["content"], str):
        return message
    return {**message, "content": [b for b in message["content"] if getattr(b, "type", None) not in _THINKING_BLOCKS]}


def _trim_history() -> None:
    """Drop the oldest exchanges once the conversation gets large.

    Only cuts at a real user prompt, so a tool_use block is never separated from
    its tool_result -- the API rejects that pairing. A cut also strips every thinking
    block: each is bound to the exact conversation before it, so one replayed after
    a cut is rejected (400) on accounts that enforce the binding.
    """
    trimmed = False
    while _history_chars() > MAX_HISTORY_CHARS:
        cut = next(
            (
                i
                for i in range(1, len(_history))
                if _history[i]["role"] == "user" and isinstance(_history[i]["content"], str)
            ),
            None,
        )
        if cut is None:
            break  # nothing safe to drop
        del _history[:cut]
        trimmed = True
    if trimmed:
        # A message that held only thinking would go out empty, which the API rejects
        _history[:] = [m for m in map(_without_thinking, _history) if m["content"]]


def _track_usage(reply: Reply) -> None:
    counts = reply.counts
    for key, n in counts.items():
        bosco.usage[key] += n
    bosco.usage["calls"] += 1
    bosco.usage["cost_usd"] = round(bosco.usage["cost_usd"] + reply.cost_usd, 4)


def _phase_label(kind: str, tool_name: str) -> str:
    """Spinner wording for a content block the model just started."""
    if kind == "tool_use":
        return _TOOL_PHASES.get(tool_name, "working")
    return _PHASES.get(kind, "thinking")


def _show_phase(kind: str, tool_name: str) -> None:
    """Follow the model through a turn on the spinner.

    A retry sets its own red wording; the next block overwrites it, which is right --
    events only resume once the retried request is producing content again.
    """
    if _active_spinner is not None:
        _active_spinner.message = f"🐶  Bosco is {_phase_label(kind, tool_name)}:"


class _Refused(Exception):
    """The model declined this turn."""


def _refusal_note(details, label="Claude") -> str:
    """What to tell the user about a declined request. The details can be None, and often lack an explanation."""
    reason = details and (details.explanation or details.category)
    declined = f"{label} declined this request ({reason})." if reason else f"{label} declined this request."
    return f"{declined} It was dropped from the conversation, so you can keep going."


def _log_refusal(model: str, details, round_num: int) -> None:
    """Record a declined round: the model, the category, and round without logging user input.

    Round 0 was declined on the prompt itself; a later round was declined after tool results.
    """
    category = getattr(details, "category", None)
    log.warning(f"Bosco refusal: model={model} category={category} round={round_num}")


def _send(model: str):
    """One round of the conversation on the given model, with its usage tracked."""
    with _spinner("🐶  Bosco is thinking:"):
        response = MODELS[model].send(
            on_phase=_show_phase,
            model=model,
            max_tokens=MAX_TOKENS,
            effort=_effort(),
            system=_system_prompt(),
            tools=TOOL_SCHEMAS,
            history=list(_history),
        )
    _track_usage(response)
    return response


def _run_turn(namespace: dict) -> None:
    """Send the current history, running tools until the model is done."""
    model = _model()
    adapter = MODELS[model]
    fallback = adapter.fallback
    if fallback and MODELS.get(fallback) is not adapter:
        raise ValueError("Fallback must use the same model adapter")
    fell_back = False
    for round_num in range(MAX_TOOL_ROUNDS):
        response = _send(model)

        # Content is empty or partial on a refusal, so none of it is shown or kept.
        if response.stop_reason == "refusal" and fallback and model != fallback:
            _log_refusal(model, response.stop_details, round_num)
            cprint("darkyellow", f"{model} declined this request; retrying on {fallback}.")
            fell_back = True
            model = fallback
            response = _send(fallback)
        if response.stop_reason == "refusal":
            _log_refusal(model, response.stop_details, round_num)
            raise _Refused(_refusal_note(response.stop_details, adapter.label))

        text = _text_of(response)
        if text:
            render_markdown(text)

        # A cut-off reply can end in a half-written tool call with no result to pair with,
        # which would fail every later request, so it is shown but not kept.
        if response.stop_reason == "max_tokens":
            cprint("darkyellow", f"Reply hit the {MAX_TOKENS}-token limit and was cut off; it was not kept.")
            return

        _history.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            return

        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            if block.name == "run_python" and bosco.show_code:
                cprint("grey", block.input.get("code", ""))
            with _spinner("🐶  Bosco is working:"):
                content = dispatch(block.name, block.input, namespace)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": content})
        _history.append({"role": "user", "content": results})

        # A settings tool can change models immediately within the same family.
        if not fell_back:
            selected = _model()
            if MODELS[selected] is adapter:
                model = selected

    cprint("darkyellow", f"Stopped after {MAX_TOOL_ROUNDS} tool rounds.")


def _close_pending_tools(note: str) -> None:
    """Give any unanswered tool_use blocks a result.

    An interrupt can land after the model asks for a tool but before we return the
    result. The API rejects that pairing on the next call, so the conversation
    would be stuck; closing them out keeps the history usable.
    """
    if not _history or _history[-1]["role"] != "assistant":
        return
    pending = [b for b in _history[-1]["content"] if getattr(b, "type", None) == "tool_use"]
    if pending:
        _history.append(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": b.id, "content": note} for b in pending],
            }
        )


def _resume_turn() -> None:
    """Run the turn, first answering any tool call a failed attempt left pending."""
    _close_pending_tools("Failed: AWS SSO token expired (since renewed); run it again if still needed.")
    _run_turn(_namespace())


def _ask(prompt: str) -> None:
    """One user turn against the shared history."""
    global _cache_note
    _cache_note = cache_text()
    bosco_utils.previous_session()  # snapshot before this turn's save replaces it
    _history.append({"role": "user", "content": job_updates(prompt)})
    _trim_history()
    turn_start = len(_history)
    refused = False
    try:
        # Quiet routine INFO chatter from the code Bosco runs; restored afterwards.
        # An expired SSO token offers a renewal, then the turn picks up where it stopped.
        with log_level():
            with_sso_renewal(_resume_turn)
    except _Refused as e:
        # A declined prompt would only be declined again if resent, so the turn leaves no trace.
        refused = True
        del _history[turn_start - 1 :]
        cprint("darkyellow", str(e))
    except KeyboardInterrupt:
        _close_pending_tools("Interrupted by the user before this finished.")
        cprint("darkyellow", "Interrupted. (Ctrl-C again at the prompt to exit.)")
    except Exception as e:
        _close_pending_tools(f"Failed: {type(e).__name__}")
        cprint("red", f"{type(e).__name__}: {e}")
    finally:
        if not refused:
            _record_turn(prompt, _history[turn_start:])


def _record_turn(prompt: str, turn: list) -> None:
    """Add this turn to the last-session record and save it.

    A turn that read the previous session continues it, so the thread survives any
    number of restarts; topics Bosco noted this turn apply before the turn is filed.
    """
    calls = [
        b for m in turn if m["role"] == "assistant" for b in m["content"] if getattr(b, "type", None) == "tool_use"
    ]
    names = {b.name for b in calls}
    if "read_last_session" in names:
        _window.continue_from(bosco_utils.previous_session())
    for b in calls:
        if b.name == "note_topic":
            _window.note_topic(b.input["title"], b.input.get("new", False))
    _window.add(prompt, _reply_text(turn), worked=bool(names - _BOOKKEEPING_TOOLS))
    _window.save()


def _reply_text(messages: list) -> str:
    """The text Bosco showed the user across a turn's assistant messages (tool calls left out)."""
    texts = [
        b.text for m in messages if m["role"] == "assistant" for b in m["content"] if getattr(b, "type", None) == "text"
    ]
    return "\n\n".join(t.strip() for t in texts if t.strip())


def bosco(prompt: str = None):
    """Chat with Bosco, the Workbench ML agent.

    Just type a question at the prompt -- anything that isn't valid Python is
    routed here. `bosco <question>` works too, for text that is valid Python.

    bosco.show_code = True        -> also echo the code Bosco runs
    bosco.personality = "pirate"  -> voice: chipper (default), professional, pirate
    bosco.settings("list")        -> show models on this route
    bosco.settings("switch", ID)  -> select a model for this session
    bosco.settings("save")        -> save the current model as your default
    bosco.settings("reset")       -> return to your default model
    bosco.settings("fast_on")     -> low effort until fast_off or REPL exit
    bosco.usage                   -> session token counts + estimated cost_usd

    BOSCO_MODEL and BOSCO_EFFORT in the Workbench config set the model and how hard it
    works. Bare `bosco` shows them; ask Bosco to change them.
    """
    if prompt:
        _ask(prompt)
        return
    cprint("lightpurple", "🐶  Just ask -- type a question at the prompt.")
    cprint("grey", '(Shift+Enter = newline. Say "show code"/"hide code", or set bosco.show_code.)')
    u = bosco.usage
    cprint("grey", _model_status())
    cprint("grey", f"personality={bosco.personality}  show_code={bosco.show_code}")
    cprint("grey", f"calls={u['calls']}  in={u['input']}  out={u['output']}  cost=${u['cost_usd']:.2f}")


# Echo the code Bosco runs. Off by default; set True to follow along.
bosco.show_code = False
bosco.settings = model_settings

# The agent's voice: "chipper" (default), "professional", or "pirate".
bosco.personality = DEFAULT_PERSONALITY

# Cumulative token counts + estimated USD for the session; type `bosco.usage` to see them.
bosco.usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "calls": 0, "cost_usd": 0.0}


# A line transformer routes plain English to Bosco so you never switch modes:
# whatever you type that isn't valid Python becomes a question. Explicit
# `bosco ...` still works; valid Python, magics, and help (`obj?`) run normally.
_BOSCO_LINE = re.compile(r"^\s*bosco(\s+(?P<rest>.*))?\s*$")

# CommandCompiler tells apart *invalid* Python (SyntaxError -> a Bosco question)
# from *incomplete* Python (returns None -> a multi-line block still being typed,
# which we must leave alone so IPython keeps collecting lines).
_compile = codeop.CommandCompiler()


def _defined(name: str) -> bool:
    """True if the name resolves in the REPL session or as a builtin."""
    return name in _namespace() or hasattr(builtins, name)


# A call, an index, or an attribute lookup means the user was writing code, so a
# typo like `df2.head()` gets an immediate NameError instead of an agent turn.
# Replies to Bosco are bare names and operators.
_CODE_SHAPED = (ast.Call, ast.Subscript, ast.Attribute)


def _all_names_undefined(src: str) -> bool:
    """True if src is an expression that could only ever raise NameError.

    Which makes it an answer to Bosco -- "both", "sure", "not sure", "aqsol or pxr" --
    rather than code. Anything naming something real in the session runs as Python.
    """
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, OverflowError):
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        return False  # assignments, imports, and statements are code
    nodes = list(ast.walk(tree))
    if any(isinstance(node, _CODE_SHAPED) for node in nodes):
        return False
    names = [node.id for node in nodes if isinstance(node, ast.Name)]
    return bool(names) and not any(_defined(name) for name in names)


def _bosco_transform(lines):
    if not lines:
        return lines
    src = "".join(lines).strip()
    if not src:
        return lines

    # Explicit `bosco ...` / bare `bosco` -> always route (even if valid Python)
    match = _BOSCO_LINE.match(lines[0].rstrip("\n"))
    if match:
        rest = (match.group("rest") or "").strip()
        if len(lines) > 1:
            rest = (rest + "\n" + "".join(lines[1:])).strip()
        if rest.startswith("="):  # `bosco = ...` is an assignment, not a question
            return lines
        return [f"bosco({rest!r})\n" if rest else "bosco()\n"]

    # Leave IPython special syntax (magics, shell, prefix help) alone.
    if src[0] in "%!/,;@?":
        return lines

    # `?` is never valid Python, and in a REPL you can talk to it means a question.
    # IPython's help operator lives on the prefix form here: `?Model`, `??Model`.
    if src.endswith("?"):
        return [f"bosco({src!r})\n"]

    # Nothing it names exists, so it is a reply to Bosco ("both", "sure", "not sure"),
    # not code. Anything naming something real in the session still runs.
    if _all_names_undefined(src):
        return [f"bosco({src!r})\n"]

    try:
        if _compile(src, "<bosco>", "exec") is None:
            return lines  # incomplete block -> IPython keeps collecting
    except (SyntaxError, ValueError, OverflowError):
        return [f"bosco({src!r})\n"]  # not Python -> a question for Bosco
    return lines  # valid Python -> run it normally


def _install_newline_keys(shell) -> None:
    """Make Shift+Enter / Option+Enter insert a newline at the main REPL prompt.

    Terminals can't send a distinct Shift+Enter, so users map it to Ctrl-J
    (hex 0x0a). Ctrl-J otherwise behaves as Enter, which is what we are
    deliberately overriding.
    """
    app = getattr(shell, "pt_app", None)
    if app is None:  # simple prompt / no terminal
        return

    @app.key_bindings.add("c-j")
    @app.key_bindings.add("escape", "enter")
    def _newline(event):
        event.current_buffer.insert_text("\n")


def register():
    """Install the `bosco <text>` line transformer on the running shell."""
    from IPython import get_ipython

    shell = get_ipython()
    if shell and _bosco_transform not in shell.input_transformers_cleanup:
        shell.input_transformers_cleanup.append(_bosco_transform)
        _install_newline_keys(shell)
