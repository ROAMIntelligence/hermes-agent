"""Kanban triage specifier — flesh out a one-liner into a real spec.

``hermes kanban specify [task_id | --all]`` records a *specification* for a
task and promotes it out of triage. It asks the auxiliary LLM for a tightened
title + concrete body for a Triage task, then flips it ``triage -> todo`` via
``kanban_db.specify_triage_task``.

A task that was born in ``ready`` or ``blocked`` never passes through the
Triage column, so it could not be specified at all before [193]: the loader
refused every status but ``triage``. Those statuses are specifiable too, but a
specification must never *unblock* a card -- the block is the human's question,
not the spec's -- so only ``triage`` is promoted (``todo``); a ``ready`` card
stays ``ready`` and a ``blocked`` card keeps its status and its ``block_kind``.
Those cards take a direct, no-LLM path: the body they already carry is
recorded as the specification, after the same schema check triage output gets
(``spec_problem``), so a stub is never stamped as a spec.

Mirrors ``hermes_cli/goals.py``: same aux-client pattern, same "empty config
=> skip, don't crash" tolerance. One shot, no retry loop. JSON mode is not
requested (works on providers without it); the parse is lenient and falls
back to "whole reply is the body" so a malformed reply never strands a task.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

from utils import env_int

HERMES_KANBAN_SPECIFY_MAX_TOKENS = max(1500, env_int("HERMES_KANBAN_SPECIFY_MAX_TOKENS", 6000))

logger = logging.getLogger(__name__)

#: Statuses a specification may be recorded from. ``triage`` is the only one
#: that is promoted (to ``todo``); the other two keep their status.
SPECIFIABLE_STATUSES = frozenset({"triage", "ready", "blocked"})


_SYSTEM_PROMPT = """You are the Kanban triage specifier for the Hermes Agent board.
A user dropped a rough idea into the Triage column. Your job is to turn it
into a concrete, actionable task spec that an autonomous worker can pick up
and execute without further clarification.

Output a single JSON object with exactly two keys:

  {
    "title": "<tightened task title, <= 80 chars, imperative voice>",
    "body":  "<multi-line spec, see structure below>"
  }

The body MUST include these sections, each prefixed with a bold markdown
heading, in this order:

  **Goal** — one sentence, user-facing outcome.
  **Approach** — 2-5 bullets on how a worker should tackle it.
  **Acceptance criteria** — checklist of concrete, verifiable conditions.
  **Out of scope** — short list of things NOT to touch (omit if nothing
      obvious; never invent scope creep).

Rules:
  - Keep the tightened title close in meaning to the original idea — do
    NOT invent a different project.
  - If the original idea is already detailed, preserve its substance and
    just reformat into the sections above.
  - Never add invented requirements the user didn't hint at.
  - No preamble, no closing remarks, no code fences around the JSON.
  - Output only the JSON object and nothing else.
"""


_USER_TEMPLATE = """Task id: {task_id}
Current title: {title}
Current body:
{body}
"""


@dataclass
class SpecifyOutcome:
    """Result of specifying a single task."""

    task_id: str
    ok: bool
    reason: str = ""
    new_title: Optional[str] = None
    #: status the task was in when the spec was recorded
    source_status: str = ""
    #: status the card is left in by the spec (``todo`` only from triage)
    new_status: str = ""
    #: True when the card was NOT stamped because its body is not a spec
    skipped: bool = False


def _truncate(text: str, limit: int) -> str:
    # Plain length clamp for LLM prompt fields; these never reach a terminal, so no escape stripping here.
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _extract_json_blob(raw: str, fence_re: re.Pattern = _FENCE_RE) -> Optional[dict]:
    """Lenient JSON object extraction: strip code fences, take the first ``{``
    to the last ``}``. None if nothing parses to a dict."""
    if not raw:
        return None
    stripped = fence_re.sub("", raw.strip())
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first == -1 or last == -1 or last <= first:
        return None
    try:
        val = json.loads(stripped[first : last + 1])
    except (ValueError, json.JSONDecodeError):
        return None
    return val if isinstance(val, dict) else None


def _nonblank(v) -> Optional[str]:
    return v if isinstance(v, str) and v.strip() else None


_STACK_FIT_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*+>][ \t]+)?[*_`]*Stack[ \t]*fit[*_`]*[ \t]*:.*$",
    re.IGNORECASE,
)
_REDTEAM_MARKER_LINE_RE = re.compile(r"(?m)^<!--[ \t]*redteam:.*-->[ \t]*$")


def _guardrail_segments(body: str) -> list[str]:
    """Verbatim spans a rewrite must carry forward.

    * every ``Stack fit:`` line in the card's own prose (the stack-fit gate
      reads plain, bullet-prefixed and bold/backtick-wrapped forms);
    * the red-team provenance tail: from the sweep's ``<!-- redteam: ... -->``
      marker to the end of the body. The sweep splices its block at the tail,
      so anything riding behind the marker is part of the same span and is
      carried rather than risk losing it.
    """
    if not body:
        return []
    tail_at: Optional[int] = None
    marker = _REDTEAM_MARKER_LINE_RE.search(body)
    if marker:
        tail_at = marker.start()
    segments: list[str] = []
    for m in _STACK_FIT_LINE_RE.finditer(body):
        if tail_at is not None and m.start() >= tail_at:
            continue
        seg = m.group(0).rstrip()
        if seg and seg not in segments:
            segments.append(seg)
    if tail_at is not None:
        segments.append(body[tail_at:].rstrip())
    return segments


def _preserve_guardrails(new_body: str, original_body: str) -> str:
    """Re-attach, byte-exact, any guardrail span the rewrite dropped.

    No-op — returns ``new_body`` unchanged — when the card carried neither
    span, or when the rewrite already kept every span.
    """
    missing = [s for s in _guardrail_segments(original_body) if s not in new_body]
    if not missing:
        return new_body
    return new_body.rstrip() + "\n\n" + "\n\n".join(missing) + "\n"


def _title_body(parsed: dict) -> tuple[Optional[str], Optional[str]]:
    """``(title, body)`` from an LLM reply: title stripped, body verbatim,
    either None when missing/blank."""
    title = _nonblank(parsed.get("title"))
    return (title.strip() if title else None), _nonblank(parsed.get("body"))


def _profile_author(default: str = "specifier") -> str:
    """Same identity contract as ``hermes_cli.kanban._profile_author``; ``$USER`` as the last
    resort for a human running the CLI outside any profile."""
    from hermes_cli.profiles import current_profile_name
    return current_profile_name() or os.environ.get("USER") or default


# A heading may be wrapped in markdown emphasis, a list bullet, a checkbox, a
# blockquote or an ATX/setext hash run; all of those normalise away before the
# comparison. Casefold, so "ACCEPTANCE CRITERIA" counts.
_HEADING_LEAD_RE = re.compile(r"^[\s>*#`_\-\[\]()]*")
_HEADING_TRAIL_RE = re.compile(r"[\s*`:_.\-\[\]()]*$")
_ACCEPTANCE = "acceptance criteria"


def _normalise_heading(line: str) -> str:
    return _HEADING_TRAIL_RE.sub("", _HEADING_LEAD_RE.sub("", line)).strip().casefold()


def spec_problem(title: Optional[str], body: Optional[str]) -> str:
    """Why ``(title, body)`` is not a real specification; ``""`` when it is.

    A specification is non-empty, has a title, and carries an
    acceptance-criteria block with at least one item under it. This is the
    gate in front of every ``specified`` event: an empty or unparseable body
    is an ERROR (no event), never a quiet success.
    """
    if not (title or "").strip():
        return "blank title"
    if not (body or "").strip():
        return "blank body"
    lines = body.splitlines()
    for i, line in enumerate(lines):
        if _normalise_heading(line).startswith(_ACCEPTANCE):
            if any(rest.strip() for rest in lines[i + 1 :]):
                return ""
            return "empty acceptance-criteria block"
    return "no acceptance-criteria block"


def sha256_text(text: Optional[str]) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _load_specifiable_task(task_id: str) -> tuple[Optional[kb.Task], str]:
    """``(task, "")`` when the task exists and can carry a spec, else ``(None, reason)``."""
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, task_id)
    if task is None:
        return None, "unknown task id"
    if task.status not in SPECIFIABLE_STATUSES:
        return None, f"task is not specifiable (status={task.status!r})"
    return task, ""


def _task_prompt_fields(task: kb.Task) -> dict[str, str]:
    """Bounded ``task_id``/``title``/``body`` for the user prompt templates."""
    return {
        "task_id": task.id,
        "title": _truncate(task.title or "", 400),
        "body": _truncate(task.body or "(no body)", 4000),
    }


def _call_aux(verb: str, task_id: str, *, aux_task: str, system: str, user: str,
              max_tokens: int, timeout: int, log: logging.Logger = logger) -> tuple[Optional[str], str]:
    """One auxiliary LLM call; ``(reply_text, "")`` or ``(None, reason)``.

    ``call_llm`` applies all ``auxiliary.<aux_task>.*`` config (provider/model/
    base_url, extra_body, reasoning_effort, retries). Imported lazily so a
    missing aux client degrades to a skip instead of an import-time crash.
    """
    try:
        from agent.auxiliary_client import call_llm
    except Exception as exc:  # pragma: no cover — import smoke test
        log.debug("%s: auxiliary client import failed: %s", verb, exc)
        return None, "auxiliary client unavailable"
    # Specify/decompose run outside any agent turn (CLI, dashboard route, gateway watcher), so no
    # conversation affinity scope is bound and the relay-affinity headers (x-opencode-session, the
    # OpenRouter/Portal sticky key) are omitted — the OpenCode Go relay rejects that with 400
    # MissingSessionID (#112043). Declare a per-task scope, but only when none is already bound so an
    # in-turn caller keeps its conversation's key.
    from agent.portal_tags import get_affinity_scope, reset_affinity_scope, set_affinity_scope
    affinity_token = None if get_affinity_scope() else set_affinity_scope(f"kanban:{task_id}")
    try:
        # Route through call_llm so auxiliary.triage_specifier.* config (provider/model/base_url,
        # extra_body, reasoning_effort, retries) all apply — the direct-create path dropped extra_body
        # (#35566).
        resp = call_llm(
            task=aux_task,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.3,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    except Exception as exc:
        suffix = " — skipping" if verb == "specify" else ""
        log.info("%s: API call failed for %s (%s)%s", verb, task_id, exc, suffix)
        return None, f"LLM error: {type(exc).__name__}"
    finally:
        if affinity_token is not None:
            reset_affinity_scope(affinity_token)
    try:
        return resp.choices[0].message.content or "", ""
    except Exception:
        return "", ""


_SWEEP: Optional[list[SpecifyOutcome]] = None


def reset_sweep() -> None:
    """Start a fresh ``--all`` accounting window (called once per CLI run)."""
    global _SWEEP
    _SWEEP = []


def _record(outcome: SpecifyOutcome) -> SpecifyOutcome:
    if _SWEEP is not None:
        _SWEEP.append(outcome)
    return outcome


def _specified_shas(task_id: str) -> set[str]:
    """``spec_sha256`` values already recorded for this task (best effort)."""
    try:
        with kbc.connect_closing() as conn:
            rows = conn.execute(
                "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'specified'",
                (task_id,),
            ).fetchall()
    except Exception:
        return set()
    out: set[str] = set()
    for row in rows:
        try:
            payload = json.loads(row["payload"] or "{}")
        except Exception:
            continue
        if isinstance(payload, dict) and payload.get("spec_sha256"):
            out.add(str(payload["spec_sha256"]))
    return out


def sweep_summary() -> Optional[str]:
    """One-line tally for the run just finished; None when no card was attempted."""
    if not _SWEEP:
        return None
    skipped = sum(1 for o in _SWEEP if o.skipped)
    failed = sum(1 for o in _SWEEP if not o.ok and not o.skipped)
    specified = sum(1 for o in _SWEEP if o.ok and o.reason == "specified")
    already = sum(1 for o in _SWEEP if o.ok and o.reason == "already specified")
    line = f"specified {specified}, skipped-no-spec {skipped}"
    if already:
        line += f", already specified {already}"
    if failed:
        line += f", failed {failed}"
    return line


def describe_outcome(outcome: SpecifyOutcome) -> str:
    """Human line for one successful outcome.

    A triage specification reads exactly as it did before [193] (byte-identical,
    so scripts and logs keyed on it keep working); the direct path says plainly
    that the card was not promoted.
    """
    if outcome.source_status == "triage":
        return f"Specified {outcome.task_id} → todo{f' — retitled: {outcome.new_title!r}' if outcome.new_title else ''}"
    if outcome.reason == "already specified":
        return (f"Specified {outcome.task_id} — spec already recorded, "
                f"status stays {outcome.source_status}")
    return f"Specified {outcome.task_id} — recorded spec, status stays {outcome.source_status}"


def specify_task(
    task_id: str,
    *,
    author: Optional[str] = None,
    timeout: Optional[int] = None,
    backfill: bool = False,
) -> SpecifyOutcome:
    """Specify one task and record a ``specified`` event.

    From ``triage`` the body is rewritten by the auxiliary LLM and the card is
    promoted to ``todo``. From ``ready``/``blocked`` the body the card already
    carries is recorded as-is (no LLM) and the status is left alone -- a
    specification must never unblock a card. Expected failures (unknown id,
    non-specifiable status, no aux client, API error, a body that is not a
    spec) surface as ``ok=False`` so an ``--all`` sweep continues. Re-running
    on a card whose body already has a ``specified`` event is a no-op.
    """
    task, reason = _load_specifiable_task(task_id)
    if task is None:
        return _record(SpecifyOutcome(task_id, False, reason))

    source_status = task.status
    author = author or _profile_author()
    new_title: Optional[str] = None
    new_body: Optional[str] = None

    if source_status == "triage":
        raw, reason = _call_aux(
            "specify", task_id, aux_task="triage_specifier", system=_SYSTEM_PROMPT,
            user=_USER_TEMPLATE.format(**_task_prompt_fields(task)),
            max_tokens=HERMES_KANBAN_SPECIFY_MAX_TOKENS, timeout=timeout or 120,
        )
        if raw is None:
            return _record(SpecifyOutcome(task_id, False, reason,
                                          source_status=source_status, new_status=source_status))
        raw = raw.strip()

        parsed = _extract_json_blob(raw)
        if parsed is None:
            # Whole reply becomes the body; the user can edit afterward.
            if not raw:
                return _record(SpecifyOutcome(task_id, False, "LLM returned an empty response",
                                              source_status=source_status,
                                              new_status=source_status))
            new_title, new_body = None, raw
        else:
            new_title, new_body = _title_body(parsed)
            if new_body is None and new_title is None:
                return _record(SpecifyOutcome(task_id, False, "LLM response missing title and body",
                                              source_status=source_status,
                                              new_status=source_status))

        if new_body is not None:
            # The rewrite replaces the body wholesale: re-attach any guardrail span
            # (Stack fit line / red-team provenance tail) the model did not echo,
            # byte-exact. Cards carrying neither span are untouched.
            new_body = _preserve_guardrails(new_body, task.body or "")

    effective_title = new_title if new_title is not None else task.title
    effective_body = new_body if new_body is not None else task.body
    problem = spec_problem(effective_title, effective_body)
    if problem:
        return _record(SpecifyOutcome(
            task_id, False, f"not a substantive spec: {problem}",
            source_status=source_status, new_status=source_status, skipped=True,
        ))

    already = sha256_text(effective_body) in _specified_shas(task_id)
    with kbc.connect_closing() as conn:
        ok = kb.specify_triage_task(
            conn,
            task_id,
            title=new_title,
            body=new_body,
            author=author,
            backfill=backfill,
            expected_status=source_status,
        )
    if not ok:
        # Race: the card moved (or was archived) across the read/LLM/write window.
        reason = ("task moved out of triage before promotion" if source_status == "triage"
                  else "task moved out of a specifiable status")
        return _record(SpecifyOutcome(task_id, False, reason,
                                      source_status=source_status,
                                      new_status=source_status))
    return _record(SpecifyOutcome(
        task_id, True, "already specified" if already else "specified",
        new_title=new_title, source_status=source_status,
        new_status="todo" if source_status == "triage" else source_status,
    ))


def list_specifiable_ids(*, tenant: Optional[str] = None) -> list[str]:
    """Ids the sweep should touch: every triage card, then every ``ready``/``blocked``
    card that carries no ``specified`` event yet, oldest first; ``tenant`` narrows it."""
    with kbc.connect_closing() as conn:
        triage = kb.list_tasks(conn, status="triage", tenant=tenant, include_archived=False)
        rows = conn.execute(
            "SELECT DISTINCT task_id FROM task_events WHERE kind = 'specified'"
        ).fetchall()
        specified = {row["task_id"] for row in rows}
        pending = []
        for status in ("ready", "blocked"):
            for t in kb.list_tasks(conn, status=status, tenant=tenant, include_archived=False):
                if t.id not in specified:
                    pending.append(t)
    pending.sort(key=lambda t: (t.created_at or "", t.id))
    return [t.id for t in triage] + [t.id for t in pending]


def list_triage_ids(*, tenant: Optional[str] = None) -> list[str]:
    """Kept for the shared ``--all`` driver and older callers: the sweep set.

    Before [193] this was the triage column only; the driver calls it for
    ``--all``, so it now returns everything a specification may be recorded
    from. Use :func:`list_specifiable_ids` in new code.
    """
    return list_specifiable_ids(tenant=tenant)
