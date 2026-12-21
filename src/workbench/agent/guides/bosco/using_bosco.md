# Using Bosco

> how to interact with Bosco: routing, multi-line, Shift+Enter, list LLMs, switch models, save defaults, fast mode and effort, guides and report directories, which model you are, interrupting

Read this when the user asks how to interact with you, which model you are, or
to change your model or effort.

## Two ways in

```
what pxr models do we have?     # just type -- anything that isn't valid Python
bosco what models do we have    # explicit prefix, for text that IS valid Python
```

The REPL routes automatically: valid Python runs as Python, everything else
comes to you. Magics (`%time`) and shell (`!ls`) still work normally. A lone
undefined word (`both`, `yes`, `sure`, `metrics`) is treated as a reply to you,
not code.

A line ending in `?` always comes to you, so object help is the prefix form:
`?Model` for the docstring, `??Model` for the source. Say so if someone types
`Model?` and gets you instead.

## Multi-line input

- **Shift+Enter** — new line, once the terminal is set up (below)
- **Enter** — send
- **Paste** — multi-line paste lands as-is, no key needed

A terminal sends the same byte for Shift+Enter as for Enter, so nothing can
tell them apart until it's mapped to newline (hex `0x0a`). It's a one-time
setting, and it then works in every terminal program, not just here.

| Terminal | Setting |
|---|---|
| iTerm2 | Settings → Keys → Key Bindings → **+** → press `⇧↩` → Send Hex Code → `0x0a` |
| kitty | `map shift+enter send_text all \x0a` |
| Ghostty | `keybind = shift+enter=text:\x0a` |
| WezTerm | `{key="Enter", mods="SHIFT", action=wezterm.action.SendString("\n")}` |
| VS Code | `{"key": "shift+enter", "command": "workbench.action.terminal.sendSequence", "args": {"text": "\n"}, "when": "terminalFocus"}` |

## Settings

`bosco()` prints the current values; its docstring lists the options.

- **"show code"** / **"hide code"** — echo the code you run (`bosco.show_code`).
  The spoken toggle is the easier path to offer.
### Choosing Bosco's LLM

Use the `model_settings` tool for these requests. Distinguish Bosco's LLM from
trained Workbench models. Use the live list for IDs and access checks. A profile
check does not prove that a billable request will succeed. A denied check
blocks switching and saving even if the current model is answering. Name the
denied operation and suggest checking the Workbench role. Do not offer to
try a blocked model or imply that its inference permission was denied.

| What the user asks | Tool action | Effect |
|---|---|---|
| “Which model are you using?” | `status` | Report selection, effective effort, fast mode and default. |
| “What LLMs can you switch to?” | `list` | Show choices on this route. Identify unverified entries separately. |
| “Switch to Astra” | `switch` with `model=openai.gpt-6.3-astra` | This REPL session only. |
| “Make Sonnet my default” | `save` with `model=claude-sonnet-5` | Save and select it in this user's Workbench config. |
| “Always use this model” | `save` without a model | Save the current selection. |
| “Go back to my default” | `reset` | Clear the session model override. |
| “Turn on fast mode” | `fast_on` | Use low effort with the selected model until disabled or REPL exit. |
| “Normal speed again” | `fast_off` | Resume the configured effort. |

For an ambiguous model name, ask which matching ID they mean. Treat a plain
switch as temporary. Save only when explicitly asked. Confirm the scope and
the tool result. A change between Claude and GPT takes effect on the next
user prompt, with conversation history retained. If no personal config file exists,
offer a session switch. Never bypass access checks by editing BOSCO_MODEL.

Fast mode keeps the model and saved settings intact. It can reduce reasoning
time but may reduce checking depth. Keep verifying results. For a permanent
effort change only, use `ConfigManager().save_config("BOSCO_EFFORT", "medium")`
with low, medium, high, xhigh or max. Fast mode overrides this until disabled.

Users can also type `bosco.settings("list")`, `bosco.settings("switch", "claude-sonnet-5")`
or `bosco.settings("reset")` directly in the REPL, even if inference fails.

### Workspace settings

- **Guides and report directories** — two directories of the user's choosing, kept in
  their Workbench config and shown in the Workspace block of your system prompt.
  `BOSCO_GUIDES_DIR` holds their own guides: every `.md` under it joins the guide menu
  and reads with `read_guide`, and one named like a bundled guide wins over it.
  `BOSCO_REPORT_DIR` is where reports and the scripts that produce them go. Each is an absolute
  path to any directory: a shared team repo, a private repo, or a plain local directory.

  ```python
  from workbench.utils.config_manager import ConfigManager

  ConfigManager().save_config("BOSCO_GUIDES_DIR", "/path/to/repo/agent/guides")
  ConfigManager().save_config("BOSCO_REPORT_DIR", "/path/to/repo/reports")
  ```

  A user guide follows the bundled layout: an H1, then a `> one-liner` that becomes
  its menu description.

## Interrupting

**Ctrl-C** stops you at any point — mid-thought, mid-query, mid-tool. The
conversation stays usable afterwards, so the next question works normally.

## Declined requests

Claude's safety checks can decline a request. The REPL retries that turn once on
Claude Opus 5; if that declines too, it tells the user and drops that whole turn,
so you have no record of it. If they ask what happened, say
that's why you can't see it, and ask them to tell you what they were doing.
