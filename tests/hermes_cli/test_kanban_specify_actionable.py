"""`hermes kanban specify` reaches ready/blocked cards, not just triage.

``_load_triage_task`` refused every status but ``triage``, so a card born
``ready``/``blocked`` could never record a ``specified`` event, while the triage
valve (``fleet_health.py``) and ``kanban_governor.py`` classify cards only from
``task_events.kind='specified'``. Ready/blocked cards get the spec recorded
(no LLM, no status change); triage keeps the aux-LLM rewrite + promotion. Both
paths refuse a body without an acceptance-criteria block. The aux LLM is mocked.
"""

from __future__ import annotations

import argparse
import hashlib
import json as jsonlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import kanban as kanban_cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_specify as spec


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _patch_aux_client(content: str):
    """Patch ``call_llm`` at its source module (#35566); returns ``(patcher, mock)``."""
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    mock_fn = MagicMock(return_value=resp)
    return patch("agent.auxiliary_client.call_llm", mock_fn), mock_fn


SPEC_BODY = "**Goal**\nShip it.\n\n**Acceptance criteria**\n- [ ] it ships with a test.\n"
NO_AC_BODY = "**Goal**\nShip it.\n\n**Approach**\n- just do it.\n"
REWRITE = jsonlib.dumps({"title": "Refined", "body": SPEC_BODY})


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _task(task_id: str) -> kb.Task:
    with kbc.connect() as conn:
        return kb.get_task(conn, task_id)


def _specified(task_id: str) -> list[kb.Event]:
    with kbc.connect() as conn:
        return [e for e in kb.list_events(conn, task_id) if e.kind == "specified"]


def _create(*, title: str = "Ship the thing", body: str = SPEC_BODY, triage: bool = False,
            tenant=None) -> str:
    with kbc.connect() as conn:
        return kb.create_task(conn, title=title, body=body, triage=triage, tenant=tenant)


def _create_blocked(*, body: str = SPEC_BODY) -> str:
    tid = _create(body=body)
    with kbc.connect() as conn:
        assert kb.block_task(conn, tid, reason="needs a human", kind="needs_input")
    return tid


def _run_cli(*argv: str) -> int:
    root = argparse.ArgumentParser()
    subp = root.add_subparsers(dest="cmd")
    kanban_cli.build_parser(subp)
    return kanban_cli.kanban_command(root.parse_args(["kanban", *argv]))


def test_ready_card_records_spec_without_llm_or_status_change(kanban_home):
    tid = _create()
    before = _task(tid)
    assert before.status == "ready"

    p, aux = _patch_aux_client(REWRITE)
    with p:
        outcome = spec.specify_task(tid, author="ace")

    assert (outcome.ok, outcome.reason) == (True, "specified")
    assert (outcome.source_status, outcome.new_status, outcome.new_title) == ("ready", "ready", None)
    aux.assert_not_called()
    assert _task(tid) == before  # no column of the card moved
    (event,) = _specified(tid)
    assert event.payload["source_status"] == "ready"
    assert event.payload["spec_sha256"] == _sha(before.body)
    assert event.payload["actor"] == "ace"
    assert event.payload["backfill"] is False
    assert event.payload["changed_fields"] == []
    assert spec.describe_outcome(outcome) == f"Specified {tid} — recorded spec, status stays ready"


def test_blocked_card_keeps_status_and_block_kind(kanban_home):
    tid = _create_blocked()
    before = _task(tid)
    assert (before.status, before.block_kind) == ("blocked", "needs_input")

    p, aux = _patch_aux_client(REWRITE)
    with p:
        outcome = spec.specify_task(tid, author="ace")

    assert outcome.ok is True
    assert (outcome.source_status, outcome.new_status) == ("blocked", "blocked")
    aux.assert_not_called()
    after = _task(tid)
    assert after.status == "blocked"
    assert after.block_kind == "needs_input"
    assert after == before
    (event,) = _specified(tid)
    assert event.payload["source_status"] == "blocked"


def test_triage_card_with_substantive_rewrite_is_promoted(kanban_home):
    tid = _create(body="rough idea", triage=True)

    p, aux = _patch_aux_client(REWRITE)
    with p:
        outcome = spec.specify_task(tid, author="ace")

    assert (outcome.ok, outcome.reason, outcome.new_title) == (True, "specified", "Refined")
    assert (outcome.source_status, outcome.new_status) == ("triage", "todo")
    aux.assert_called_once()
    task = _task(tid)
    assert task.status in {"todo", "ready"}  # parent-free => recompute_ready lifts it to ready
    (event,) = _specified(tid)
    assert event.payload["source_status"] == "triage"
    assert event.payload["spec_sha256"] == _sha(task.body)
    # The triage human line is byte-identical to the pre-change CLI line.
    assert spec.describe_outcome(outcome) == f"Specified {tid} → todo — retitled: 'Refined'"


def test_triage_card_with_non_substantive_rewrite_stays_in_triage(kanban_home):
    tid = _create(body="rough idea", triage=True)

    p, aux = _patch_aux_client(jsonlib.dumps({"title": "Refined", "body": NO_AC_BODY}))
    with p:
        outcome = spec.specify_task(tid, author="ace")

    assert outcome.ok is False
    assert outcome.reason.startswith("not a substantive spec")
    assert outcome.skipped is True
    aux.assert_called_once()
    assert _specified(tid) == []
    task = _task(tid)
    assert task.status == "triage"
    assert (task.title, task.body) == ("Ship the thing", "rough idea")  # the rewrite was not written


def test_ready_card_without_acceptance_criteria_is_skipped(kanban_home):
    tid = _create(body=NO_AC_BODY)

    p, aux = _patch_aux_client(REWRITE)
    with p:
        outcome = spec.specify_task(tid, author="ace")

    assert outcome.ok is False
    assert outcome.reason == "not a substantive spec: no acceptance-criteria block"
    aux.assert_not_called()
    assert _specified(tid) == []
    assert _task(tid).status == "ready"


def test_respecifying_an_unchanged_card_is_idempotent(kanban_home):
    tid = _create()
    assert spec.specify_task(tid, author="ace").reason == "specified"

    again = spec.specify_task(tid, author="ace")

    assert (again.ok, again.reason) == (True, "already specified")
    assert len(_specified(tid)) == 1
    assert spec.describe_outcome(again) == f"Specified {tid} — spec already recorded, status stays ready"


def test_unknown_or_unspecifiable_task(kanban_home):
    assert spec.specify_task("t_doesnotexist", author="ace").reason == "unknown task id"

    parent = _create(title="parent")
    with kbc.connect() as conn:
        child = kb.create_task(conn, title="child", body=SPEC_BODY, parents=[parent])
    assert _task(child).status == "todo"
    outcome = spec.specify_task(child, author="ace")
    assert (outcome.ok, outcome.reason) == (False, "task is not specifiable (status='todo')")
    assert _specified(child) == []


def test_sweep_specifies_every_unspecified_actionable_card_once(kanban_home, capsys):
    ready = [_create(title=f"ready {i}") for i in range(3)]
    blocked = [_create_blocked() for _ in range(2)]
    triage = _create(title="rough", body="rough idea", triage=True)
    already = _create(title="already specified")
    assert spec.specify_task(already, author="ace").ok is True
    cards = [*ready, *blocked, triage, already]

    p, aux = _patch_aux_client(REWRITE)
    with p:
        rc = _run_cli("specify", "--all", "--author", "ace")
    out = capsys.readouterr().out

    assert rc == 0
    assert "specified 6, skipped-no-spec 0" in out
    aux.assert_called_once()  # only the triage card goes through the LLM
    counts = {tid: len(_specified(tid)) for tid in cards}
    assert set(counts.values()) == {1}

    # Immediately again: every card now carries a spec, so nothing is a candidate —
    # the sweep records nothing, reports no outcome and does not double an event.
    with p:
        rc = _run_cli("specify", "--all", "--author", "ace")
    out = capsys.readouterr().out
    assert rc == 0
    assert spec.sweep_summary() is None
    assert "Specified" not in out
    assert {tid: len(_specified(tid)) for tid in cards} == counts


def test_sweep_skips_cards_without_a_substantive_spec(kanban_home, capsys):
    cards = [_create(title=f"finding {i}", body=NO_AC_BODY) for i in range(2)]

    p, aux = _patch_aux_client(REWRITE)
    with p:
        rc = _run_cli("specify", "--all", "--author", "ace")
    captured = capsys.readouterr()

    assert "specified 0, skipped-no-spec 2" in captured.out
    assert rc == 1  # every candidate failed: the sweep's honest exit signal
    aux.assert_not_called()
    assert all(_specified(tid) == [] for tid in cards)
    assert captured.err.count("not a substantive spec") == 2


def test_triage_rewrite_never_lands_on_a_card_that_left_triage(kanban_home):
    """The rewrite is computed for a triage card across an LLM call of up to 120 s; a card that
    moved on meanwhile (the governor's rule-4 return writes ``status='ready'`` directly) must not
    receive it — the pre-change refusal, not a rewrite of a live ready card."""
    tid = _create(body="rough idea", triage=True)
    original = _task(tid)

    def _moved_during_call(**_kwargs):
        with kbc.connect() as conn:
            conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = REWRITE
        return resp

    with patch("agent.auxiliary_client.call_llm", MagicMock(side_effect=_moved_during_call)):
        outcome = spec.specify_task(tid, author="ace")

    assert (outcome.ok, outcome.reason) == (False, "task moved out of triage before promotion")
    task = _task(tid)
    assert (task.status, task.title, task.body) == ("ready", original.title, original.body)
    assert _specified(tid) == []


def test_specifiable_ids_put_triage_first_then_unspecified_actionable_by_age(kanban_home):
    old_ready = _create(title="old ready", tenant="a")
    blocked = _create_blocked()
    triage = _create(title="rough", body="rough idea", triage=True, tenant="a")
    spec_d = _create(title="carries a spec", tenant="a")
    other = _create(title="other tenant", tenant="b")
    with kbc.connect() as conn:
        conn.execute("UPDATE tasks SET tenant = 'a' WHERE id = ?", (blocked,))
        for age, tid in enumerate([old_ready, blocked, triage, spec_d, other]):
            conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?", (1_000 + age, tid))
    assert spec.specify_task(spec_d, author="ace").ok is True

    assert spec.list_specifiable_ids(tenant="a") == [triage, old_ready, blocked]
    assert spec.list_specifiable_ids() == [triage, old_ready, blocked, other]
    assert spec.list_triage_ids(tenant="a") == spec.list_specifiable_ids(tenant="a")


@pytest.mark.parametrize(("title", "body", "problem"), [
    ("t", "**Acceptance criteria**\n- [ ] works", ""),
    ("t", "## Acceptance Criteria:\n\n1. works", ""),
    ("t", "> - `acceptance criteria`\nworks", ""),
    ("t", "intro\nACCEPTANCE CRITERIA (must pass)\n- works", ""),
    ("", "**Acceptance criteria**\n- works", "blank title"),
    (None, None, "blank title"),
    ("t", " \n\t\n", "blank body"),
    ("t", None, "blank body"),
    ("t", "intro\n**Acceptance criteria**\n\n   \n", "empty acceptance-criteria block"),
    ("t", "Goal only.\nNo criteria here.", "no acceptance-criteria block"),
    ("t", "Write acceptance criteria later.", "no acceptance-criteria block"),
])
def test_spec_problem(title, body, problem):
    assert spec.spec_problem(title, body) == problem
