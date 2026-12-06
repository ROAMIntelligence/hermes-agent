"""Tests for kb.specify_triage_task — the DB-layer spec write: triage is
promoted to todo, ready/blocked record the spec and keep their status.
LLM-free by design."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _create_triage(conn, title="rough idea", body=None, assignee=None):
    return kb.create_task(
        conn,
        title=title,
        body=body,
        assignee=assignee,
        triage=True,
    )


def test_specify_promotes_triage_to_todo(kanban_home):
    with kbc.connect() as conn:
        tid = _create_triage(conn, title="rough idea")
        assert kb.get_task(conn, tid).status == "triage"
    with kbc.connect() as conn:
        ok = kb.specify_triage_task(
            conn,
            tid,
            title="Refined: rough idea",
            body="**Goal**\nDo the thing.",
            author="specifier-bot",
        )
    assert ok is True
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
    # No parents → recompute_ready should have flipped it past todo to ready.
    assert task.status == "ready"
    assert task.title == "Refined: rough idea"
    assert "**Goal**" in (task.body or "")


def test_specify_rejects_blank_title(kanban_home):
    with kbc.connect() as conn:
        tid = _create_triage(conn, title="rough")
    with kbc.connect() as conn, pytest.raises(ValueError):
        kb.specify_triage_task(conn, tid, title="   ", body="ok")


def test_specify_records_audit_comment_only_when_author_given(kanban_home):
    # With author → comment added.
    with kbc.connect() as conn:
        tid1 = _create_triage(conn, title="a")
        kb.specify_triage_task(
            conn, tid1, title="A-spec", body="b", author="ace"
        )
        comments1 = kb.list_comments(conn, tid1)
    assert len(comments1) == 1
    assert "Specified" in comments1[0].body
    assert comments1[0].author == "ace"

    # Without author → no comment (silent).
    with kbc.connect() as conn:
        tid2 = _create_triage(conn, title="b")
        kb.specify_triage_task(conn, tid2, title="B-spec", body="b")
        comments2 = kb.list_comments(conn, tid2)
    assert comments2 == []


def _specified(conn, task_id):
    return [e for e in kb.list_events(conn, task_id) if e.kind == "specified"]


@pytest.mark.parametrize(("source", "with_open_parent", "landed"), [
    ("triage", True, "todo"),     # the writer sets todo; an open parent keeps it there
    ("triage", False, "ready"),   # parent-free: recompute_ready lifts it to ready
    ("ready", False, "ready"),
    ("blocked", False, "blocked"),
])
def test_specify_promotion_matrix(kanban_home, source, with_open_parent, landed):
    """Only triage is promoted; ready/blocked record the spec and keep status + block_kind."""
    with kbc.connect() as conn:
        parents = [kb.create_task(conn, title="open parent")] if with_open_parent else []
        tid = kb.create_task(conn, title="card", body="body", parents=parents, triage=source == "triage")
        if source == "blocked":
            assert kb.block_task(conn, tid, reason="ask", kind="needs_input")
        before = kb.get_task(conn, tid)
    assert before.status == source

    with kbc.connect() as conn:
        assert kb.specify_triage_task(conn, tid, author="ace") is True
        after = kb.get_task(conn, tid)
        events = _specified(conn, tid)

    assert after.status == landed
    assert after.block_kind == before.block_kind
    assert [e.payload["source_status"] for e in events] == [source]


def test_specify_event_payload_schema(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", body="old body")
        assert kb.specify_triage_task(conn, tid, body="new body", author="  ace  ") is True
        (event,) = _specified(conn, tid)
        comments = kb.list_comments(conn, tid)
        task = kb.get_task(conn, tid)

    assert event.payload == {
        "source_status": "ready",
        "spec_sha256": hashlib.sha256(task.body.encode("utf-8")).hexdigest(),
        "actor": "ace",
        "backfill": False,
        "changed_fields": ["body"],
    }
    assert task.status == "ready"
    assert [c.body for c in comments] == ["Specified — updated body (status stays ready)."]

    with kbc.connect() as conn:
        anon = kb.create_task(conn, title="card", body="b")
        assert kb.specify_triage_task(conn, anon, backfill=True) is True
        (event,) = _specified(conn, anon)
    assert (event.payload["actor"], event.payload["backfill"]) == (None, True)


def test_specify_second_identical_call_records_nothing(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", body="spec body")
        assert kb.specify_triage_task(conn, tid, author="ace") is True
        assert kb.specify_triage_task(conn, tid, author="ace") is True
        assert len(_specified(conn, tid)) == 1


def test_specify_matches_only_hashed_payloads_and_never_raises_on_legacy_ones(kanban_home):
    """Legacy `specified` events carry no spec_sha256 (41 live ones are NULL — json.loads(None)
    raises TypeError); none of them may raise or count as the same spec."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", body="spec body")
        for i, raw in enumerate([None, '{"changed_fields": ["body"]}', "not json", '["a list"]']):
            conn.execute(
                "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
                "VALUES (?, NULL, 'specified', ?, ?)", (tid, raw, i + 1),
            )
        conn.commit()
        assert kb.specify_triage_task(conn, tid, author="ace") is True
        events = _specified(conn, tid)
    assert len(events) == 5
    assert events[-1].payload["spec_sha256"] == hashlib.sha256(b"spec body").hexdigest()


def test_specify_expected_status_guards_a_moved_card(kanban_home):
    """A caller that validated the card in one status gets False — and no write — once it moved."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", body="body")
        assert kb.specify_triage_task(conn, tid, title="rewrite", expected_status="triage") is False
        task = kb.get_task(conn, tid)
        events = _specified(conn, tid)
    assert (task.status, task.title, events) == ("ready", "card", [])

