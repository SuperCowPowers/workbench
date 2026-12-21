"""Tools Bosco can call, and their schemas."""

import io
import logging
import contextlib
import traceback
from pathlib import Path
from typing import List, Optional

from workbench.utils import bosco_utils
from workbench.utils.web_utils import EGRESS_MODE

GUIDES_DIR = Path(__file__).parent / "guides"

# Always injected into the system prompt, so they are not guides and stay out of GUIDES_DIR.
PROMPTS_DIR = Path(__file__).parent / "prompts"
PERSONALITIES_FILE = PROMPTS_DIR / "personalities.md"
EGRESS_FILE = PROMPTS_DIR / "egress.md"
DEFAULT_PERSONALITY = "chipper"

# Always injected into the system prompt (not offered in the lazy-read menu).
ALWAYS_LOADED = {"general"}

# User-owned directories, kept in the Workbench config: the user's own guides, and
# where reports and the scripts behind them go. Unset means not asked yet; "" means declined.
GUIDES_DIR_KEY = "BOSCO_GUIDES_DIR"
REPORT_DIR_KEY = "BOSCO_REPORT_DIR"

# Tool output lands in history and is resent every round after, so keep it tight.
# Hitting this usually means filtering belonged in the query.
MAX_OUTPUT_CHARS = 4000


def _config_dir(key: str) -> Optional[Path]:
    """The directory saved under a config key, or None when unset or declined."""
    from workbench.utils.config_manager import ConfigManager

    value = ConfigManager().get_config(key)
    return Path(value).expanduser() if value else None


def user_guide_paths() -> List[Path]:
    """The user's own guides, from their configured guides directory."""
    guides_dir = _config_dir(GUIDES_DIR_KEY)
    return sorted(guides_dir.rglob("*.md")) if guides_dir and guides_dir.is_dir() else []


def guide_paths() -> List[Path]:
    """Every lazy-read guide, from the bucket directories and the root alike."""
    return sorted(p for p in GUIDES_DIR.rglob("*.md") if p.stem not in ALWAYS_LOADED)


def guide_names() -> List[str]:
    """Names of the lazy-read best-practice guides (excludes always-loaded ones)."""
    return sorted(p.stem for p in guide_paths())


def _description(path: Path) -> str:
    """The `> one-liner` under a guide's H1, or empty when it has none."""
    head = path.read_text(encoding="utf-8").splitlines()[:5]
    return next((line.lstrip("> ").strip() for line in head if line.startswith(">")), "")


def guide_index() -> str:
    """Guide names with their one-line descriptions, for the system prompt.

    Names alone don't tell Claude what a guide covers, so it skips ones that
    would have answered the question. The description is the `> one-liner`
    under each guide's H1, so the index stays in sync with the files.

    Guides are grouped under their bucket directory so the menu can be scanned by
    task; ungrouped ones list last. `read_guide` takes the bare name either way.
    """
    buckets = {}
    for path in guide_paths():
        bucket = "" if path.parent == GUIDES_DIR else path.parent.name
        buckets.setdefault(bucket, []).append(path)

    lines = []
    for bucket in sorted(b for b in buckets if b):
        lines.append(f"  {bucket}/")
        lines += [f"    {p.stem:18} {_description(p)}".rstrip() for p in buckets[bucket]]
    lines += [f"  {p.stem:18} {_description(p)}".rstrip() for p in buckets.get("", [])]

    user_guides = user_guide_paths()
    if user_guides:
        lines.append(f"  user guides ({_config_dir(GUIDES_DIR_KEY)})/")
        lines += [f"    {p.stem:18} {_description(p)}".rstrip() for p in user_guides]
    return "\n".join(lines)


def general_guide() -> str:
    """The always-loaded general instructions, injected into the system prompt."""
    path = GUIDES_DIR / "general.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _sections(path: Path) -> dict:
    """Map each `## name` header in a markdown file to its body text."""
    sections, current = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {name: "\n".join(body).strip() for name, body in sections.items()}


def personality_names() -> List[str]:
    """The selectable personality names."""
    return list(_sections(PERSONALITIES_FILE))


def personality_text(name: str) -> str:
    """Body of the selected personality, falling back to the default."""
    sections = _sections(PERSONALITIES_FILE)
    return sections.get(name) or sections.get(DEFAULT_PERSONALITY, "")


def egress_text() -> str:
    """The egress rules for the configured mode, injected into the system prompt."""
    return _sections(EGRESS_FILE).get(EGRESS_MODE, "")


# Where the conversation itself goes. The egress modes cover requests the agent
# makes; this covers the prompts, which carry whatever it has already read.
PROVIDER_EGRESS = {
    "bedrock": ("This conversation runs through Amazon Bedrock in the user's AWS " "account using the Workbench role."),
    "anthropic": (
        "This conversation runs on Claude through the Anthropic API rather than the "
        "user's own AWS account, so prompt content -- including anything you read from "
        "their files, dataframes, or artifacts -- leaves this machine. Whose key it is "
        "is not something you can see, so don't claim it either way. Say this plainly "
        "if they ask."
    ),
    "trial": (
        "This conversation runs on Claude through the SuperCowPowers trial proxy, which "
        "forwards to Bedrock with zero data retention. Prompt content -- including "
        "anything you read from their files, dataframes, or artifacts -- leaves this "
        "machine and reaches SuperCowPowers. Say so plainly if they ask, and mention "
        "that connecting their own AWS account keeps it in-house."
    ),
}


# Local mode changes what is reachable before any guide is read, so it goes in the
# system prompt rather than a guide the agent may or may not open.
LOCAL_MODE_TEXT = """## This session

There is **no AWS account** here — the REPL came up in local mode.

- Artifacts are files on this machine. The bare `DataSource`, `FeatureSet`, `Model`,
  and `Endpoint` names are the local classes, and `pub_data` is the usual data source.
- **Constructing anything from `workbench.api` raises `FatalConfigError`** — it builds
  an AWS client. That includes `CachedMeta`. The bound `models()`, `feature_sets()`,
  `data_sources()`, and `endpoints()` already read local storage; use those.
- Publishing, deployed endpoints, monitoring, contests, and promotion need an account.
  Say so rather than working around it.

Read the `local_models` guide before building anything here."""


def mode_text() -> str:
    """The session-shape block for the system prompt, empty on an AWS session."""
    from workbench.utils.config_manager import ConfigManager

    return "" if ConfigManager().config_okay() else LOCAL_MODE_TEXT


CACHE_DOWN_TEXT = """## Cache

The Workbench Redis cache **is not reachable** right now (VPN or Redis tunnel down).

- Tell the user at the start of your reply, unless you already have earlier in this
  conversation and nothing has changed.
- Use `Meta()` and the plain artifact classes, not `CachedMeta` or the `Cached*`
  classes, and not the bound `models()`/`feature_sets()`/`data_sources()`/`endpoints()`:
  those go through the cache and fail or stall when it drops mid-session.
- Redis connection errors in captured logs are this; don't diagnose them."""


def cache_text() -> str:
    """The cache-down block for the system prompt, empty when Redis answers or in local mode."""
    from workbench.utils.config_manager import ConfigManager
    from workbench.utils.redis_cache import redis_reachable

    if not ConfigManager().config_okay() or redis_reachable():
        return ""
    return CACHE_DOWN_TEXT


# How an unset directory gets chosen; {when} is the moment Bosco asks
WORKSPACE_ASK_TEXT = """- **{label}**: not chosen yet. {when}, ask where they want {what}, offering both kinds
  of place: a local directory (`~/<local dir>/{leaf}`) or one inside a repo
  (`<path to your repo>/{leaf}`). Any directory they name works. Check whether it exists
  (`os.path.isdir` on the expanded path); if it doesn't, ask whether they want you to
  create it, and create it only on a yes. Then save the absolute path, which applies at
  once and on every later session. Pass their path as a raw string, since a Windows
  path's backslashes break a plain literal:
  `ConfigManager().save_config("{key}", os.path.abspath(os.path.expanduser(r"<their path>")))`.
  If they don't want one, save `""` and don't ask again."""


def workspace_text() -> str:
    """The user's guides and report directories for the system prompt, or the ask for unset ones."""
    from workbench.utils.config_manager import ConfigManager

    cm = ConfigManager()
    can_ask = not cm.using_default_config  # a session-only config (local mode) can't remember the answer
    lines = []

    guides_dir = _config_dir(GUIDES_DIR_KEY)
    if guides_dir:
        lines.append(
            f"- **Guides**: `{guides_dir}` holds the user's own guides, listed under 'user guides' "
            "below and read with `read_guide`. When they ask you to write a guide down, it goes here."
        )
    elif can_ask and cm.get_config(GUIDES_DIR_KEY) is None:
        lines.append(
            WORKSPACE_ASK_TEXT.format(
                label="Guides",
                when="Before your first piece of work this session",
                what="a directory for their own guides",
                leaf="agent/guides",
                key=GUIDES_DIR_KEY,
            )
        )

    report_dir = _config_dir(REPORT_DIR_KEY)
    if report_dir:
        lines.append(
            f"- **Reports**: `{report_dir}` is where reports and the scripts that produce them go, "
            "rather than the working directory, unless the user names another place."
        )
    elif can_ask and cm.get_config(REPORT_DIR_KEY) is None:
        lines.append(
            WORKSPACE_ASK_TEXT.format(
                label="Reports",
                when="The first time you are about to write a report",
                what="PDF reports and the scripts that make them to go",
                leaf="reports",
                key=REPORT_DIR_KEY,
            )
        )
    return "## Workspace\n\n" + "\n".join(lines) if lines else ""


def provider_egress_text() -> str:
    """Where this session's conversation goes, for the system prompt."""
    from workbench.utils.llm_utils import llm_provider

    return PROVIDER_EGRESS.get(llm_provider(), "")


def read_guide(name: str) -> str:
    """Read a guide by name, from the user's guides directory or whichever bundled bucket holds it.

    Stems are unique across buckets, so the bare name is the address. A bucket
    prefix or an .md suffix is tolerated rather than treated as a miss. A user
    guide wins over a bundled one of the same name.
    """
    stem = Path(name).stem
    user_guides = user_guide_paths()
    for path in [p for p in user_guides if p.stem == stem] + list(GUIDES_DIR.rglob(f"{stem}.md")):
        return path.read_text(encoding="utf-8")
    available = sorted(set(guide_names()) | {p.stem for p in user_guides})
    return f"No guide named '{name}'. Available: {', '.join(available)}"


# Loggers to watch during a run. The `workbench` logger sets `propagate = False`
# (it owns its own handlers), so a root handler alone would miss it — watch both.
_CAPTURED_LOGGERS = ("", "workbench")


class _CaptureHandler(logging.Handler):
    """Collect WARNING+ records emitted while Bosco's code runs.

    Workbench code often logs an error and returns an empty/None result rather
    than raising. Those log lines go to the handlers' original stdout, which
    `redirect_stdout` doesn't touch, so `run_python`'s buffer stays clean and
    Bosco never learns why the result was empty. This hands them back.
    """

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextlib.contextmanager
def _capture_logs():
    """Attach a capture handler to the watched loggers for the duration."""
    handler = _CaptureHandler()
    loggers = [logging.getLogger(name) for name in _CAPTURED_LOGGERS]
    for lg in loggers:
        lg.addHandler(handler)
    try:
        yield handler
    finally:
        for lg in loggers:
            lg.removeHandler(handler)


def _format_captured(records: list) -> str:
    """Render captured records as `LEVEL logger: message`, repeats collapsed.

    A log-in-a-loop would otherwise flood the output; identical (level, logger,
    message) lines fold into one with a `(xN)` count, preserving first-seen order.
    """
    counts, order = {}, []
    for r in records:
        key = (r.levelname, r.name, r.getMessage())
        if key not in counts:
            order.append(key)
        counts[key] = counts.get(key, 0) + 1
    lines = []
    for level, name, message in order:
        suffix = f" (x{counts[(level, name, message)]})" if counts[(level, name, message)] > 1 else ""
        lines.append(f"{level} {name}: {message}{suffix}")
    return "\n".join(lines)


def run_python(code: str, namespace: dict) -> str:
    """Execute code in the REPL namespace and return stdout plus any error.

    The namespace is the live REPL session, so anything assigned here stays
    available to the user afterwards. WARNING+ log records emitted during the run
    are appended too — Workbench often logs a failure and returns empty rather
    than raising, and those lines never reach stdout.
    """
    buffer = io.StringIO()
    with _capture_logs() as captured:
        try:
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                exec(code, namespace)
        except Exception:
            buffer.write(traceback.format_exc())

    output = buffer.getvalue().strip()
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + f"\n... [truncated, {len(output)} chars total]"

    logged = _format_captured(captured.records)
    if logged:
        # Budget the log section separately so it can't starve real stdout/tracebacks.
        if len(logged) > MAX_OUTPUT_CHARS:
            logged = logged[:MAX_OUTPUT_CHARS] + f"\n... [truncated, {len(logged)} chars total]"
        section = f"--- logged during execution (not stdout) ---\n{logged}"
        output = f"{output}\n\n{section}" if output else section

    return output or "(no output)"


TOOL_SCHEMAS = [
    {
        "name": "model_settings",
        "description": (
            "Manage Bosco's own LLM, not ML artifacts. Use status for current settings, list for model IDs. "
            "Switch is session-only. Save only on explicit request for a persistent default (omit model to save "
            "the current selection). Reset returns to the default. Fast mode temporarily lowers effort."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "status", "switch", "save", "reset", "fast_on", "fast_off"],
                },
                "model": {"type": "string", "description": "Exact ID from list for switch or save."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "run_python",
        "description": (
            "Execute Python in the user's live Workbench REPL session. Workbench "
            "classes (DataSource, FeatureSet, Model, Endpoint, Meta, ...) are already "
            "imported. Variables you assign persist for the user. Use print() to see "
            "values -- only stdout is returned."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source to execute"}},
            "required": ["code"],
        },
    },
    {
        "name": "read_guide",
        "description": (
            "Read a Workbench best-practices guide. Read the relevant guide before "
            "building anything non-trivial -- they carry conventions that are not "
            "obvious from the API alone."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Guide name, without .md"}},
            "required": ["name"],
        },
    },
    {
        "name": "save_session",
        "description": (
            "Save a report on where this session ended up, when the user asks. Distill: "
            "the goal, artifacts by name, what was concluded, what is still open. Not a "
            "transcript. Read the 'sessions' guide for the format. Pass project to save a "
            "shared project session: read the existing one first and update it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Short session name, e.g. 'logd-cleanup'"},
                "report": {"type": "string", "description": "Report markdown, distilled to conclusions"},
                "project": {"type": "string", "description": "Project that owns it, e.g. 'pxr'; omit for the user's"},
            },
            "required": ["name", "report"],
        },
    },
    {
        "name": "read_session",
        "description": (
            "Recall a saved session report. Use the bare name for your own, '<user>/<name>' "
            "for someone else's, or pass project for a project session."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Session name, or '<user>/<name>'"},
                "project": {"type": "string", "description": "Project that owns it, e.g. 'pxr'; omit for a user's"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "read_last_session",
        "description": (
            "The user's previous Bosco session: their recent prompts and your replies, oldest "
            "first, replies clipped. Read it when they refer to earlier work or want to pick up "
            "where they left off."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "note_topic",
        "description": (
            "Name what the user is working on, for the session record and the next REPL's "
            "greeting. Call it with new=true when they start a different piece of work, and "
            "with new=false to sharpen the current title as the work moves on (e.g. 'PK curve "
            "metrics: AUC done, Cmax open'). A few words; not every turn."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "A few words on the work, its state if useful"},
                "new": {"type": "boolean", "description": "True when this is a different piece of work"},
            },
            "required": ["title", "new"],
        },
    },
]


def dispatch(name: str, tool_input: dict, namespace: dict) -> str:
    """Run a tool by name and return its result as text."""
    if name == "model_settings":
        from workbench.agent.bosco import model_settings

        return model_settings(tool_input.get("action"), tool_input.get("model"))
    if name == "run_python":
        return run_python(tool_input["code"], namespace)
    if name == "read_guide":
        return read_guide(tool_input["name"])
    if name == "read_session":
        return bosco_utils.read_session(tool_input["name"], project=tool_input.get("project"))
    if name == "read_last_session":
        return bosco_utils.read_last_session()
    if name == "note_topic":
        return "Noted."  # filed with the turn's record once the turn ends
    if name == "save_session":
        try:
            path = bosco_utils.save_session(tool_input["name"], tool_input["report"], project=tool_input.get("project"))
            return f"Saved to {path}"
        except ValueError as e:
            return str(e)
    return f"Unknown tool: {name}"
