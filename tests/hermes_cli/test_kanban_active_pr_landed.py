"""Step 4 of ``check_respawn_guard``: an ``active_pr`` guard must read the words
around a PR mention, not just the URL.

A comment that RECORDS a landed PR ("merged — PR #989 → squash b867d61e0",
"Landed + live-verified. PR #987 → squash c1dfd6b4 on main") is a completion
receipt; treating it as an open PR froze five ready cards for 18 h+ on
2026-11-28 (t_8f5a7e3d) while every dispatch tick appended another
``respawn_guarded`` row and nothing else. The duplicate-PR protection for a
genuinely open PR stays load-bearing: a mention with no state words, or one
that is explicitly pending, still guards.

The second half of the file pins the lift set (status/promoted/unblocked/
reclaimed, matching the ``recent_success`` branch) and the guard-episode
bookkeeping (one row per episode, one ``respawn_guard_stale`` row once an
episode outlives the threshold).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    # Fail closed: a leaked HERMES_KANBAN_DB would point these tests at a live
    # board (the box injects it into workers).
    resolved = Path(kb.kanban_db_path()).resolve()
    assert tmp_path.resolve() in resolved.parents or resolved.is_relative_to(tmp_path.resolve()), (
        f"refusing to run against {resolved}"
    )
    return home


LANDED_BODIES = [
    "## Round-2 rework merged — PR https://github.com/ROAMIntelligence/belac-deploy/pull/989 "
    "(`7882ecc11` → squash `b867d61e0`); requesting round 3 on the merged bytes.\n\n"
    "Merge receipt — head `7882ecc11`, base was main tip `85b51bcb7`, merged squash → "
    "`b867d61e07792f2e40e0b98d2418a16a3496e0a2` at 23:07:16Z. Both required items are closed on bytes.",
    "**Landed + live-verified.** PR https://github.com/ROAMIntelligence/belac-deploy/pull/987 "
    "→ squash `c1dfd6b47eacabaffe633c19fe4f84375925fae1` on `main`, CI green (`syntax` 6m42s).",
    "## VERDICT: APPROVE — review round 1 (Artifact lens); deliverable revision 1 "
    "(PR https://github.com/ROAMIntelligence/belac-deploy/pull/984 → squash `091ef847d`). "
    "merged 21:55:40Z, `merge_commit_sha = 091ef847…`, compare → behind_by=0",
    '`metadata`: {"pr_url":"https://github.com/ROAMIntelligence/belac-deploy/pull/992",'
    '"merge":{"squash":"c0a367d76bd0e6609440cd5442d318e196fda020",'
    '"post_merge":"compare c0a367d7...main identical ahead=0 behind=0"}}',
]

OPEN_BODIES = [
    "opened PR https://github.com/example/repo/pull/1029 — awaiting review, not merged.",
    "**PR**: https://github.com/example/repo/pull/1023 — head `3910bcdccd`, base `e6d50ffb`, "
    "diff confined to `scripts/nerve_delta_guard.py`.",
    "WIP https://github.com/example/repo/pull/77 — draft, do not merge yet.",
    "PR #988 merged: https://github.com/example/repo/pull/988. Also "
    "https://github.com/example/repo/pull/1030 is still open.",
]

# Review round 1 (t_8f5a7e3d) found the first cut cleared four REAL open PRs:
# a bare "merged"/"landed" anywhere in ±500 chars counted as a receipt, so
# "Never merged here", a "### What landed" heading, and "merged A into itself"
# (a data-bug sentence) all cleared the mention. Each body below is the live
# comment abridged to the causal sentences; the URL must keep guarding.
LIVE_OPEN_BODIES = [
    # t_464658cb — "PR open — handoff to review" + "Never merged here."
    "## Built, green on the box, PR open — handoff to review\n\n"
    "**PR #1001** `feat(t_464658cb): rail [165] bounded, jittered worker.adopt receipt retry`\n"
    "https://github.com/ROAMIntelligence/belac-deploy/pull/1001 — head `27e8acfcd`, "
    "base `main@1447c42b8`\n"
    "**MERGEABLE / CLEAN**, both checks green on that head. Never merged here.",
    # t_8ad36fd0 — PR-A/PR-B MERGED, the URL's PR-C is OPEN/HELD
    "Run 3 — PR-C open, all three PRs now accounted for.\n\n"
    "- PR-A #364 (schema ledger 1020–1100): MERGED.\n"
    "- PR-B #365 (staleness RETIRED pre-Phase-19 Exa codes): MERGED.\n"
    "- PR-C #377 (prescreen_shadow_log write path): OPEN, CI green, base a423ffd. "
    "https://github.com/ROAMIntelligence/ROAM-Intelligence-v2/pull/377 — HELD "
    "(backend tier), merge is Caleb's.",
    # t_aba4a0fb — "PR #461 open (DO NOT MERGE)" + a "### What landed" heading
    "## A/B done — measured, PR #461 open (build-to-ready, DO NOT MERGE)\n\n"
    "Branch `feat/dedup-jev-ab-harness` @ `71da48e` → PR "
    "https://github.com/ROAMIntelligence/ROAM-Intelligence-v2/pull/461 "
    "(base `main`, MERGEABLE, CI running).\n\n"
    "### What landed\n- `app/dedup/jev_judge.py` — judge. Nothing deleted.",
    # t_58d62c7c — "backend PR open (HELD)" + "merged A into itself" (a data bug)
    "**Checkpoint — backend PR open (HELD), FE fallback in progress**\n\n"
    "Backend PR: https://github.com/ROAMIntelligence/ROAM-Intelligence-v2/pull/370 "
    "(head 63ab38b) — HELD for Caleb's merge.\n\n"
    "**Item 1a** — enforcement folded B into A and **merged A into itself**. "
    "Whole cluster vanished from partner reads.",
]

# Review round 1 synthetics: open language beats a future squash plan, and a
# landing in a NEIGHBOURING sentence must not clear the mention's own sentence.
LIVE_OPEN_SYNTHETIC = [
    "PR #42 is open for review; we will squash-merge once approved. "
    "https://github.com/example/repo/pull/42",
    "PR #42 open for review. The earlier rail work landed on main yesterday. "
    "https://github.com/example/repo/pull/42",
]


def _task(conn, title: str = "t") -> str:
    return kb.create_task(
        conn, title=title, assignee="software-developer", completion_contract="local-only"
    )


def _comment(conn, tid: str, body: str) -> int:
    return int(kb.add_comment(conn, tid, author="software-developer", body=body))


def _event_after_newest_comment(conn, tid: str, kind: str, payload=None, *, delta: int = 5) -> None:
    """Append *kind* landing strictly after the newest comment on *tid*."""
    cutoff = conn.execute(
        "SELECT MAX(created_at) FROM task_comments WHERE task_id = ?", (tid,)
    ).fetchone()[0]
    with kb.write_txn(conn):
        kb._append_event(conn, tid, kind, payload)
        row = conn.execute(
            "SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = ?", (tid, kind)
        ).fetchone()
        conn.execute(
            "UPDATE task_events SET created_at = ? WHERE id = ?", (int(cutoff) + delta, row[0])
        )


def _event_at_newest_comment(conn, tid: str, kind: str, payload=None) -> None:
    cutoff = conn.execute(
        "SELECT MAX(created_at) FROM task_comments WHERE task_id = ?", (tid,)
    ).fetchone()[0]
    with kb.write_txn(conn):
        kb._append_event(conn, tid, kind, payload)
        row = conn.execute(
            "SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = ?", (tid, kind)
        ).fetchone()
        conn.execute("UPDATE task_events SET created_at = ? WHERE id = ?", (int(cutoff), row[0]))


# --- the defect -----------------------------------------------------------


@pytest.mark.parametrize("body", LANDED_BODIES)
def test_landed_pr_receipt_does_not_guard(kanban_home: Path, body: str) -> None:
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(conn, tid, body)
        assert kbd.check_respawn_guard(conn, tid) is None


@pytest.mark.parametrize("body", OPEN_BODIES)
def test_open_pr_mention_still_guards(kanban_home: Path, body: str) -> None:
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(conn, tid, body)
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


@pytest.mark.parametrize("body", LIVE_OPEN_BODIES + LIVE_OPEN_SYNTHETIC)
def test_live_open_pr_bodies_still_guard(kanban_home: Path, body: str) -> None:
    """The four live open-PR comments + both review synthetics must guard."""
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(conn, tid, body)
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_bare_landing_word_is_not_a_receipt(kanban_home: Path) -> None:
    """A landing verb alone (no sha / merged-at-into-on / closed shape) is not
    evidence the PR landed — fail closed."""
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(conn, tid, "PR https://github.com/example/repo/pull/77 merged yesterday.")
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_receipt_in_a_neighbouring_sentence_does_not_clear(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(
            conn,
            tid,
            "PR https://github.com/example/repo/pull/42 is open. "
            "The earlier rail work merged into main at 21:55Z.",
        )
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_neighbouring_receipt_does_not_clear_a_bare_mention(kanban_home: Path) -> None:
    """A receipt shape in the NEXT sentence must not clear a mention that says
    nothing about its own state (whole-comment scoping is what round 1 broke)."""
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(
            conn,
            tid,
            "**PR**: https://github.com/example/repo/pull/42 — head `3910bcdccd`, "
            "base `e6d50ffb`.\n\nThe earlier PR #7 merged into main at 21:55Z.",
        )
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_pending_marker_beats_a_receipt_in_the_same_sentence(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(
            conn,
            tid,
            "PR https://github.com/example/repo/pull/42 is open for review; "
            "the previous head was merged into main at 21:55Z (squash `c1dfd6b4`).",
        )
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_stale_guard_threshold_is_six_hours() -> None:
    """The live hand-port and the repo both run 6 h; a 2 h value here while
    live says 21600 was review round 1's artifact drift (t_8f5a7e3d)."""
    assert kbd._RESPAWN_GUARD_STALE_SECONDS == 6 * 3600


def test_forge_issue_only_comment_does_not_guard(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(conn, tid, "Logged as https://github.com/example/repo/issues/42, fixed in b867d61e0.")
        assert kbd.check_respawn_guard(conn, tid) is None


# --- the narrower parity hole --------------------------------------------


@pytest.mark.parametrize("kind", ["status", "promoted", "unblocked", "reclaimed"])
def test_requeue_after_pr_comment_lifts_the_guard(kanban_home: Path, kind: str) -> None:
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(conn, tid, OPEN_BODIES[1])
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"
        _event_after_newest_comment(conn, tid, kind, {"from": "todo", "to": "ready"})
        assert kbd.check_respawn_guard(conn, tid) is None


def test_same_second_requeue_stays_guarded(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid = _task(conn)
        _comment(conn, tid, OPEN_BODIES[1])
        _event_at_newest_comment(conn, tid, "status", {"from": "done", "to": "ready"})
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


# --- observability: one row per episode, one stale surface ----------------


def _guard_rows(conn, tid: str) -> list[tuple[str, dict]]:
    return [
        (r["kind"], json.loads(r["payload"]) if r["payload"] else {})
        for r in conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "AND kind IN ('respawn_guarded', 'respawn_guard_stale') ORDER BY id",
            (tid,),
        ).fetchall()
    ]


def test_guard_row_written_once_per_episode(kanban_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with kbc.connect() as conn:
        tid = _task(conn)
        with kb.write_txn(conn):
            kbd._record_respawn_guard(conn, tid, "active_pr")
            kbd._record_respawn_guard(conn, tid, "active_pr")
        rows = _guard_rows(conn, tid)
        assert rows == [("respawn_guarded", {"reason": "active_pr"})]


def test_stale_episode_surfaces_exactly_once(kanban_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kbd, "_RESPAWN_GUARD_STALE_SECONDS", 0)
    with kbc.connect() as conn:
        tid = _task(conn)
        with kb.write_txn(conn):
            kbd._record_respawn_guard(conn, tid, "active_pr")
            age = kbd._record_respawn_guard(conn, tid, "active_pr")
            assert age is not None
            assert kbd._record_respawn_guard(conn, tid, "active_pr") is None
        rows = _guard_rows(conn, tid)
        kinds = [k for k, _ in rows]
        assert kinds == ["respawn_guarded", "respawn_guard_stale"]
        payload = rows[1][1]
        assert payload["reason"] == "active_pr"
        assert payload["age_seconds"] >= 0
        assert isinstance(payload["since"], int)


def test_non_guard_event_starts_a_new_episode(kanban_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kbd, "_RESPAWN_GUARD_STALE_SECONDS", 0)
    with kbc.connect() as conn:
        tid = _task(conn)
        with kb.write_txn(conn):
            kbd._record_respawn_guard(conn, tid, "active_pr")
            kbd._record_respawn_guard(conn, tid, "active_pr")
            kb._append_event(conn, tid, "comment_added", None)
            kbd._record_respawn_guard(conn, tid, "active_pr")
        kinds = [k for k, _ in _guard_rows(conn, tid)]
        assert kinds.count("respawn_guarded") == 2
        assert kinds.count("respawn_guard_stale") == 1


def test_reason_change_starts_a_new_episode(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid = _task(conn)
        with kb.write_txn(conn):
            kbd._record_respawn_guard(conn, tid, "recent_success")
            kbd._record_respawn_guard(conn, tid, "active_pr")
        rows = _guard_rows(conn, tid)
        assert [p["reason"] for _, p in rows] == ["recent_success", "active_pr"]
