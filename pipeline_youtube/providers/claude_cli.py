"""Wrapper around `claude -p` headless CLI.

All AI calls in the pipeline go through this module. It spawns
`claude -p` as a subprocess so the user's Claude Pro/Max OAuth session
is used automatically — no ANTHROPIC_API_KEY required.

Prompt passing strategy
-----------------------
The prompt is piped via **stdin**, not the positional argument. Reason:
several `claude -p` flags use variadic parsers (e.g. `--tools <tools...>`)
that would otherwise consume the following positional prompt. Piping via
stdin avoids argument-parsing ambiguity entirely and also sidesteps the
`ARG_MAX` limit for very large Agent Teams prompts.

JSON output schema (verified at runtime on claude-code 2.1.109)
---------------------------------------------------------------
```
{
  "type": "result",
  "subtype": "success" | "error",
  "is_error": bool,
  "duration_ms": int,
  "duration_api_ms": int,
  "num_turns": int,
  "result": "...model text...",
  "session_id": "uuid",
  "total_cost_usd": float,       # theoretical API cost; $0 out-of-pocket on OAuth
  "stop_reason": "end_turn" | ...,
  "usage": {
    "input_tokens": int,
    "output_tokens": int,
    "cache_creation_input_tokens": int,
    "cache_read_input_tokens": int,
    ...
  },
  "modelUsage": { "<full_model_id>": {...} },
}
```
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..domain.errors import ClaudeBinaryError as ClaudeBinaryError

# Resolved absolute path to the `claude` binary, cached after the first
# lookup. Fixed at call time to defeat PATH-hijack attempts that place
# a malicious `claude` earlier in PATH between CLI startup and later
# invocations.
_CLAUDE_BIN: str | None = None
_CLAUDE_VERSION: str | None = None

# The global CLAUDE.md tells every response to end with a JST completion time,
# produced by *running* `date`. Stage calls pass `--tools ""` (see below), so
# the model has no shell — it writes the timestamp from imagination instead.
# That fabricated line then lands in the vault note verbatim. The pipeline's
# own instruction file was polluting the pipeline's own output.
#
# Matched narrowly: a bare JST timestamp, or (outside language-tagged fences)
# the CLAUDE.md command recognised by its own `%Y-%m-%d ... JST` format string.
# A line that merely *starts* with `date` is deliberately NOT matched — a shell
# walkthrough in a code-bearing playlist can legitimately end on one, and eating
# it would corrupt content. Language-tagged fences (```bash etc.) are never
# stripped at all: the CLAUDE.md date command is itself a valid tutorial line.
_BARE_JST_RE = re.compile(r"^[`'\"*\s]*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\s*JST[`'\"*\s]*$")
_JST_SCAFFOLD_RE = re.compile(
    r"^[`'\"*\s]*(?:"
    r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\s*JST"
    r"|(?:TZ=\S+\s+)?date\s[^\n]*%Y-%m-%d[^\n]*JST[^\n]*"
    r")[`'\"*\s]*$"
)
# A model that fenced the timestamp leaves the fence behind once it is gone.
# Optional language tag (bash, shell, …) marks a real code walkthrough.
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)\s*\w*\s*$")
_FENCE_LANGUAGE_RE = re.compile(r"^\s*(?:```|~~~)\s*(\w+)")


def _strip_cli_scaffolding(text: str) -> str:
    """Drop the fabricated JST completion line from the end of a response.

    Only trailing lines are considered, so a timestamp that is genuinely part
    of the content — a transcript line, a log excerpt mid-body — is untouched.
    Returns ``text`` unchanged when nothing matched, rather than normalising
    whitespace on every response for no reason.

    Line endings are kept as the model wrote them (``keepends``), and only the
    final terminator is trimmed: rebuilding with ``"\\n".join`` would rewrite a
    CRLF body, and a blanket ``rstrip()`` would eat the two trailing spaces that
    make a Markdown hard break.
    """
    lines = text.splitlines(keepends=True)
    kept = _without_trailing_scaffolding(lines)
    if kept is None:
        return text
    return "".join(kept).rstrip("\r\n")


def _without_trailing_scaffolding(lines: list[str]) -> list[str] | None:
    """Return ``lines`` minus the trailing scaffolding, or None if there is none."""
    last = _last_content_index(lines)
    if last is None:
        return None
    if _FENCE_RE.match(lines[last]):
        return _without_scaffolding_in_fence(lines, last)
    start = _scaffolding_start(lines, last, _JST_SCAFFOLD_RE)
    if start is None:
        return None
    return lines[: _skip_blanks_back(lines, start)]


def _without_scaffolding_in_fence(lines: list[str], close: int) -> list[str] | None:
    """Handle a response whose last block is a code fence.

    The model sometimes fences the timestamp *together with* real output. Taking
    the whole block would eat that output, and bailing out would let the
    fabricated line reach the vault — so drop only the trailing scaffold lines
    and leave the fence and whatever it still holds intact. A block that held
    nothing but scaffolding is itself scaffolding, fence included.

    Language-tagged fences (``bash`` / ``shell`` / …) are never
    touched: code-bearing playlists routinely end a walkthrough on the exact
    ``date … %Y-%m-%d … JST`` command CLAUDE.md names, and deleting that line
    (or the whole fence when it is the only line) would corrupt the note.
    Inside an unlabeled fence only bare JST timestamps count as scaffolding —
    the date-command form is left alone for the same reason.
    """
    opening = close - 1
    while opening >= 0 and not _FENCE_RE.match(lines[opening]):
        opening -= 1
    if opening < 0:
        return None
    if _FENCE_LANGUAGE_RE.match(lines[opening]):
        return None

    start = _scaffolding_start(lines, close - 1, _BARE_JST_RE)
    if start is None:
        return None

    inner = lines[opening + 1 : _skip_blanks_back(lines, start)]
    if not any(line.strip() for line in inner):
        return lines[: _skip_blanks_back(lines, opening)]
    return lines[: opening + 1] + inner + [lines[close]]


def _last_content_index(lines: list[str]) -> int | None:
    """Index of the last non-blank line, or None when there is none."""
    i = len(lines) - 1
    while i >= 0 and not lines[i].strip():
        i -= 1
    return i if i >= 0 else None


def _scaffolding_start(lines: list[str], end: int, pattern: re.Pattern[str]) -> int | None:
    """Index of the first of the scaffold lines ending at ``end``, else None.

    Blank lines between scaffold lines are absorbed; the first non-blank line
    that is not scaffolding stops the walk.
    """
    start = None
    i = end
    while i >= 0:
        if not lines[i].strip():
            i -= 1
            continue
        if not pattern.match(lines[i]):
            break
        start = i
        i -= 1
    return start


def _skip_blanks_back(lines: list[str], cut: int) -> int:
    """Move ``cut`` back over the blank lines that precede it."""
    while cut > 0 and not lines[cut - 1].strip():
        cut -= 1
    return cut


def _resolve_claude_binary() -> str:
    """Find and validate the `claude` binary. Cache + return its absolute path.

    Override path: set `PIPELINE_YOUTUBE_CLAUDE_BIN` to force a specific
    absolute path (useful for packaged Claude Code installs like
    `/opt/homebrew/bin/claude` where the user wants to pin exactly one
    binary). The override is still validated as existing + executable.
    """
    global _CLAUDE_BIN, _CLAUDE_VERSION
    if _CLAUDE_BIN is not None:
        return _CLAUDE_BIN

    override = os.environ.get("PIPELINE_YOUTUBE_CLAUDE_BIN")
    if override:
        p = Path(override)
        if not p.is_absolute():
            raise ClaudeBinaryError(
                f"PIPELINE_YOUTUBE_CLAUDE_BIN must be an absolute path: {override!r}"
            )
        if not p.is_file() or not os.access(p, os.X_OK):
            raise ClaudeBinaryError(
                f"PIPELINE_YOUTUBE_CLAUDE_BIN is not an executable file: {override!r}"
            )
        resolved = str(p.resolve())
    else:
        which = shutil.which("claude")
        if which is None:
            raise ClaudeBinaryError(
                "`claude` CLI not found in PATH. Install Claude Code or run `claude login`."
            )
        resolved = str(Path(which).resolve())

    # Probe --version so we fail fast on a non-`claude` impostor.
    try:
        result = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        raise ClaudeBinaryError(f"`{resolved} --version` failed: {type(e).__name__}: {e}") from e

    version = (result.stdout + result.stderr).strip()
    if "claude" not in version.lower():
        raise ClaudeBinaryError(
            f"`{resolved} --version` output does not mention 'claude': {version[:120]!r}"
        )

    _CLAUDE_BIN = resolved
    _CLAUDE_VERSION = version
    return resolved


def get_resolved_claude_binary() -> tuple[str, str]:
    """Return (absolute_path, version) for introspection/logging."""
    path = _resolve_claude_binary()
    return path, _CLAUDE_VERSION or ""


def _reset_claude_binary_cache_for_tests() -> None:
    """Clear the module cache so each test can point at a different fake."""
    global _CLAUDE_BIN, _CLAUDE_VERSION
    _CLAUDE_BIN = None
    _CLAUDE_VERSION = None


@dataclass(frozen=True)
class ClaudeResponse:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    total_cost_usd: float | None = None
    duration_ms: int | None = None
    session_id: str | None = None
    stop_reason: str | None = None
    raw: dict[str, Any] | None = None

    @property
    def total_tokens(self) -> int:
        """Sum of fresh input + cache creation + output (cache reads are ~free)."""
        return (
            (self.input_tokens or 0) + (self.cache_creation_tokens or 0) + (self.output_tokens or 0)
        )


class ClaudeCliError(RuntimeError):
    """Raised when `claude -p` exits non-zero or returns unparseable JSON.

    `transient=True` marks errors that are worth retrying (network blips,
    stream idle timeouts, temporary API unavailability). The retry loop
    in `invoke_claude` checks this flag.
    """

    def __init__(self, msg: str, *, transient: bool = False) -> None:
        super().__init__(msg)
        self.transient = transient


# Substrings in the claude CLI's `result` field (or stderr) that indicate
# a transient, retry-safe failure. Matching is literal-substring to stay
# robust against minor wording changes across CLI versions.
_TRANSIENT_ERROR_PATTERNS = (
    "Stream idle timeout",
    "Unable to connect to API",
    "ConnectionRefused",
    "FailedToOpenSocket",
    "Connection reset",
    "ECONNRESET",
    "ETIMEDOUT",
    "ENETUNREACH",
    "getaddrinfo EAI",
    "socket hang up",
    "503 Service Unavailable",
    "502 Bad Gateway",
    "504 Gateway Timeout",
    "overloaded_error",
)


def _is_transient_error_text(text: str) -> bool:
    """Return True if any known transient-error substring is present."""
    return any(p in text for p in _TRANSIENT_ERROR_PATTERNS)


def _invoke_claude_once(
    prompt: str,
    *,
    append_system_prompt: str | None = None,
    system_prompt: str | None = None,
    model: str = "sonnet",
    disallow_tools: bool = True,
    allowed_tools: list[str] | None = None,
    timeout: int = 600,
    resume_session: str | None = None,
    persist_session: bool = False,
    max_budget_usd: float | None = None,
    extra_args: list[str] | None = None,
) -> ClaudeResponse:
    """Call `claude -p` headless CLI and return a structured response.

    Parameters
    ----------
    prompt:
        The user message. Passed via stdin (not positional) to avoid
        argument-parser conflicts with variadic flags like `--tools`.
    append_system_prompt:
        Text to append to Claude Code's default system prompt. Use this
        for role-specific instructions that should not clobber defaults.
        Mutually exclusive with `system_prompt`.
    system_prompt:
        Replaces Claude Code's default system prompt entirely. Use this
        for Agent Teams where strict role isolation matters and default
        context (CLAUDE.md, memory, etc.) should be dropped. Cuts
        cache-creation overhead by ~23k tokens.
    model:
        Alias (`sonnet`, `haiku`, `opus`) or full model ID.
    disallow_tools:
        If True (default), passes `--tools ""` so Claude cannot invoke
        any built-in tools. Agent Teams roles are pure text generation.
        Ignored when `allowed_tools` is set.
    allowed_tools:
        Built-in tool names to enable for this call (e.g. ["WebSearch"]).
        When set, passes `--tools`/`--allowedTools` so the tools are
        available and auto-approved in headless mode. Used by Stage 01b
        transcript correction to let the model fact-check terms via web
        search. Takes precedence over `disallow_tools`.
    timeout:
        Seconds before `subprocess.run` kills the child. Agent Teams
        large-context calls may need > 600s — adjust per stage.
    resume_session:
        Session UUID to resume (from a previous ClaudeResponse). Enables
        shared cache across sequential role calls in Agent Teams.
    persist_session:
        If False (default), passes `--no-session-persistence` so the
        session is not saved to `claude --resume` history. Keeps the
        user's interactive /resume list clean.
    max_budget_usd:
        Optional cost cap (only applies to API-key users; OAuth users
        get a hard clamp from Anthropic's plan quotas).
    extra_args:
        Escape hatch for additional CLI flags not wrapped by this
        function. Example: `["--fallback-model", "haiku"]`.

    Returns
    -------
    ClaudeResponse with text, model, token counts, cost, session id.

    Raises
    ------
    ClaudeCliError if the subprocess exits non-zero or returns invalid
    JSON. Timeouts are also wrapped in ClaudeCliError.
    """
    if system_prompt is not None and append_system_prompt is not None:
        raise ValueError("system_prompt and append_system_prompt are mutually exclusive")

    claude_bin = _resolve_claude_binary()
    cmd: list[str] = [
        claude_bin,
        "-p",
        "--output-format",
        "json",
        "--model",
        model,
        # `--tools` names built-in tools only. This leaves out the MCP servers in
        # the user's own configuration.
        "--strict-mcp-config",
    ]

    if system_prompt is not None:
        cmd.extend(["--system-prompt", system_prompt])
    elif append_system_prompt is not None:
        cmd.extend(["--append-system-prompt", append_system_prompt])

    if not persist_session:
        cmd.append("--no-session-persistence")

    if resume_session is not None:
        cmd.extend(["--resume", resume_session])

    if max_budget_usd is not None:
        cmd.extend(["--max-budget-usd", str(max_budget_usd)])

    if extra_args:
        cmd.extend(extra_args)

    # Tool flags are variadic, so they must go LAST among value-taking flags
    # (their parser would otherwise consume a following positional). We pass
    # the prompt via stdin so there is no positional, but we still order these
    # last to be safe against future refactors.
    if allowed_tools:
        # Enable specific built-in tools (e.g. ["WebSearch"]) for this call.
        # `--allowedTools` auto-approves them so headless `claude -p` does not
        # block on a permission prompt; `--tools` makes them available at all.
        # Takes precedence over `disallow_tools`.
        cmd.extend(["--allowedTools", *allowed_tools])
        cmd.extend(["--tools", *allowed_tools])
    elif disallow_tools:
        cmd.extend(["--tools", ""])

    # Strip ANTHROPIC_API_KEY from the subprocess environment so
    # `claude -p` uses OAuth (Pro/Max plan quota) instead of API
    # credit billing. This prevents accidental API credit consumption.
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    # `--strict-mcp-config` is documented for configured MCP servers only. The
    # connectors of the user's claude.ai account are turned off separately.
    env["ENABLE_CLAUDEAI_MCP_SERVERS"] = "false"
    # The Artifact tool publishes a page on claude.ai. It is off by default under
    # `-p`; this keeps it off if that default changes.
    env["CLAUDE_CODE_DISABLE_ARTIFACT"] = "1"

    try:
        result = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired as e:
        # Subprocess timeout is NOT transient — we already waited the full
        # budget. Don't mark transient=True to avoid pointless retries.
        raise ClaudeCliError(f"claude -p timeout after {timeout}s (cmd: {shlex.join(cmd)})") from e
    except FileNotFoundError as e:
        raise ClaudeCliError(
            f"claude binary vanished at call time: {claude_bin!r}. "
            "Re-run after `claude login` or set PIPELINE_YOUTUBE_CLAUDE_BIN."
        ) from e

    # When claude CLI hits a network error it still writes a JSON body to
    # stdout describing the failure (is_error=true + a "result" string),
    # while the process itself exits with code 1. So check stdout FIRST
    # for a transient-error signature before falling back to the generic
    # returncode-nonzero path.
    combined_output = (result.stdout or "") + "\n" + (result.stderr or "")
    transient = _is_transient_error_text(combined_output)

    if result.returncode != 0:
        raise ClaudeCliError(
            f"claude -p exited {result.returncode}: "
            f"stderr={result.stderr[:500]!r} stdout={result.stdout[:200]!r}",
            transient=transient,
        )

    try:
        data: dict[str, Any] = json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise ClaudeCliError(
            f"invalid JSON from claude -p: {e}; stdout={result.stdout[:500]!r}"
        ) from e

    if data.get("is_error"):
        result_text = str(data.get("result", ""))
        raise ClaudeCliError(
            f"claude -p returned is_error=true: "
            f"subtype={data.get('subtype')!r} result={result_text[:500]!r}",
            transient=_is_transient_error_text(result_text),
        )

    usage = data.get("usage") or {}

    return ClaudeResponse(
        text=_strip_cli_scaffolding(str(data.get("result", ""))),
        model=model,
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        cache_read_tokens=usage.get("cache_read_input_tokens"),
        cache_creation_tokens=usage.get("cache_creation_input_tokens"),
        total_cost_usd=data.get("total_cost_usd"),
        duration_ms=data.get("duration_ms"),
        session_id=data.get("session_id"),
        stop_reason=data.get("stop_reason"),
        raw=data,
    )


# Defaults for the retry loop. Three retries with exponential backoff
# (30s → 60s → 120s, max cumulative wait 210s) absorbs the common
# "laptop resumed from sleep, network not yet up" scenario without
# adding noticeable latency to a fully-healthy run.
_DEFAULT_MAX_RETRIES = 3
_DEFAULT_RETRY_BASE_DELAY = 30.0


def invoke_claude(
    prompt: str,
    *,
    append_system_prompt: str | None = None,
    system_prompt: str | None = None,
    model: str = "sonnet",
    disallow_tools: bool = True,
    allowed_tools: list[str] | None = None,
    timeout: int = 600,
    resume_session: str | None = None,
    persist_session: bool = False,
    max_budget_usd: float | None = None,
    extra_args: list[str] | None = None,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_base_delay: float = _DEFAULT_RETRY_BASE_DELAY,
) -> ClaudeResponse:
    """Call `claude -p` with automatic retry on transient network errors.

    Wraps `_invoke_claude_once` in a retry loop for known-transient failure
    modes (stream idle timeouts, connection refused, socket hang-ups, 5xx
    responses). Other errors (subprocess timeout, bad JSON, auth issues)
    bypass the loop and propagate immediately.

    Parameters beyond those of `_invoke_claude_once`:

    max_retries:
        Maximum number of retries after the first attempt. Default 3 =
        up to 4 total attempts.
    retry_base_delay:
        Seconds to sleep before the first retry. Doubles each subsequent
        retry (30s → 60s → 120s by default). Set to 0 to disable waits
        (tests).

    Set `max_retries=0` to disable retry behavior entirely.
    """
    last_exc: ClaudeCliError | None = None
    for attempt in range(max_retries + 1):
        try:
            return _invoke_claude_once(
                prompt,
                append_system_prompt=append_system_prompt,
                system_prompt=system_prompt,
                model=model,
                disallow_tools=disallow_tools,
                allowed_tools=allowed_tools,
                timeout=timeout,
                resume_session=resume_session,
                persist_session=persist_session,
                max_budget_usd=max_budget_usd,
                extra_args=extra_args,
            )
        except ClaudeCliError as e:
            if not e.transient or attempt >= max_retries:
                raise
            last_exc = e
            delay = retry_base_delay * (2**attempt)
            sys.stderr.write(
                f"[claude_cli retry {attempt + 1}/{max_retries}] "
                f"transient error, sleeping {delay:.0f}s: {str(e)[:200]}\n"
            )
            sys.stderr.flush()
            time.sleep(delay)

    # Unreachable — the loop either returns or raises. Kept for the type
    # checker and as a guard against future logic edits.
    assert last_exc is not None
    raise last_exc
