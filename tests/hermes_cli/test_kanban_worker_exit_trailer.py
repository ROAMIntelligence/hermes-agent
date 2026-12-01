"""A dead Kanban worker is booked the same way whichever process notices it.

``_recent_worker_exits`` is filled by ``os.waitpid`` and so only knows children of
the process running the sweep; a per-tick ``hermes kanban dispatch`` process finds it
empty. The worker's own exit trailer in its log is the durable witness the sweep reads
instead, and a tripped protocol-violation budget must hold the card until an operator
unblocks it.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.quiet_single_query import (
    KANBAN_WORKER_EXIT_REASON_MARKER,
    KANBAN_WORKER_EXIT_TRAILER,
    KANBAN_WORKER_START_MARKER,
    exit_single_query,
)


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return home


def _dead_worker_with_log(conn, tid: str, pid: int, rc, reason=None) -> None:
    """Claim ``tid`` for a worker that already died ``rc`` and wrote its log — never reaped here.
    ``reason`` is the provider reason the worker appended to its exit trailer (None = bare trailer);
    ``rc=None`` models a run that died before its exit epilogue and wrote NO trailer at all.
    Every spawn writes the run-start marker first (``_default_spawn``), so earlier runs' trailers stay
    in the append-mode log and must not be read as this run's."""
    host = kb._claimer_id().split(":", 1)[0]
    kb.claim_task(conn, tid, claimer=f"{host}:w{pid}")
    conn.execute(
        "UPDATE tasks SET worker_pid=?, worker_started_at=NULL, started_at=? WHERE id=?",
        (pid, int(time.time()) - 120, tid),
    )
    conn.commit()
    run_id = conn.execute("SELECT current_run_id FROM tasks WHERE id=?", (tid,)).fetchone()["current_run_id"]
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    suffix = f"{KANBAN_WORKER_EXIT_REASON_MARKER}{reason}" if reason else ""
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n{KANBAN_WORKER_START_MARKER}run={run_id}\n")
        if rc is not None:
            f.write("the model said something\n\nResume this session with:\n  hermes --resume x\n\n"
                    f"{KANBAN_WORKER_EXIT_TRAILER}{rc}{suffix}\n")


@pytest.mark.parametrize(
    "rc, reason, event, failure_counted",
    [(0, None, "protocol_violation", False), (kb.KANBAN_RATE_LIMIT_EXIT_CODE, "rate_limit", "rate_limited", False)],
)
def test_fresh_process_sweep_books_the_logged_exit_code(kanban_home, rc, reason, event, failure_counted):
    """Empty reap registry + exit trailer in the log: a clean exit is the protocol violation
    (marker, streak, no unified-budget hit) and a 75 carrying the worker's provider reason is a
    rate-limit requeue — not a bare ``pid N not alive`` crash that counts a failure."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _dead_worker_with_log(conn, tid, 70001, rc, reason=reason)

        kbd.detect_crashed_workers(conn)

        ev = conn.execute(
            "SELECT kind FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
        run = conn.execute(
            "SELECT outcome, error, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (tid,)).fetchone()
        task = kb.get_task(conn, tid)
        assert ev["kind"] == event
        assert "not alive" not in (run["error"] or "")
        assert task.status == "ready"
        assert task.consecutive_failures == (1 if failure_counted else 0)
        # The decoded rc lands in the run row so quota (75) vs crash stays tellable after
        # the fact even though the worker_output tail is trimmed (#113611).
        assert kb._json_dict(run["metadata"]).get("exit_code") == rc
        if rc == 0:
            assert kb._json_dict(run["metadata"]).get("protocol_violation") is True
            assert kbd._protocol_violation_streak(conn, tid) == 1
            assert KANBAN_WORKER_EXIT_TRAILER not in (run["error"] or "")
        else:
            assert run["outcome"] == "rate_limited"


@pytest.mark.parametrize("earlier_reasons", [(), ("rate_limit",)])
def test_fresh_process_sweep_bare_75_is_charged(kanban_home, earlier_reasons):
    """A 75 whose trailer names no provider reason is EX_TEMPFAIL from something other than the
    throttle classifier: a charged crash, so the breaker can see it. The LAST trailer decides — an
    earlier run's marked 75 still in the append-mode log is no evidence for this one."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        for i, reason in enumerate(earlier_reasons):
            _dead_worker_with_log(conn, tid, 70100 + i, kb.KANBAN_RATE_LIMIT_EXIT_CODE, reason=reason)
            kbd.detect_crashed_workers(conn)
        assert kb.get_task(conn, tid).consecutive_failures == 0

        _dead_worker_with_log(conn, tid, 70199, kb.KANBAN_RATE_LIMIT_EXIT_CODE)
        crashed = kbd.detect_crashed_workers(conn)

        ev = conn.execute(
            "SELECT kind FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
        run = conn.execute(
            "SELECT outcome, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
        task = kb.get_task(conn, tid)
        assert ev["kind"] == "crashed"
        assert run["outcome"] == "crashed"
        assert tid in crashed and tid not in kbd.detect_crashed_workers._last_rate_limited
        assert task.status == "ready"
        assert task.consecutive_failures == 1
        meta = kb._json_dict(run["metadata"])
        assert meta.get("exit_code") == kb.KANBAN_RATE_LIMIT_EXIT_CODE
        assert meta.get("no_throttle_evidence") is True


def test_trailer_less_current_run_never_inherits_the_earlier_trailer(kanban_home):
    """A run that dies before its exit epilogue (SIGKILL / OOM / runtime cap / init death) writes
    NO trailer of its own. The append-mode log still holds the previous run's marked 75; scoping to
    the newest spawn marker must book the fresh death as a CHARGED crash, never refund it as
    rate-limited on a previous run's ``reason=rate_limit``."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _dead_worker_with_log(conn, tid, 72001, kb.KANBAN_RATE_LIMIT_EXIT_CODE, reason="rate_limit")
        kbd.detect_crashed_workers(conn)
        assert kb.get_task(conn, tid).consecutive_failures == 0

        _dead_worker_with_log(conn, tid, 72002, None)  # this run wrote the marker and nothing else
        crashed = kbd.detect_crashed_workers(conn)

        ev = conn.execute(
            "SELECT kind FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
        run = conn.execute(
            "SELECT outcome, error, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (tid,)).fetchone()
        task = kb.get_task(conn, tid)
        assert ev["kind"] == "crashed"
        assert run["outcome"] == "crashed"
        assert tid in crashed and tid not in kbd.detect_crashed_workers._last_rate_limited
        assert task.status == "ready"
        assert task.consecutive_failures == 1
        assert "not alive" in (run["error"] or "")
        assert "rate-limited" not in (run["error"] or "")
        meta = kb._json_dict(run["metadata"])
        # No trailer for this run: no inherited rc and no refund evidence.
        assert meta.get("exit_code") is None
        assert meta.get("no_throttle_evidence") is None


def test_final_output_quotes_only_the_current_run(kanban_home):
    """The board's "last output" is the CURRENT run's words. A previous run's output (and its
    ``Resume this session with:`` summary) must not be quoted after the new run's marker."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _dead_worker_with_log(conn, tid, 73001, 0)
        assert "the model said something" in kbd._worker_final_output(tid)

        log = kb.worker_log_path(tid)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n{KANBAN_WORKER_START_MARKER}run=2\ncurrent run says hi\n")
        out = kbd._worker_final_output(tid)
        assert "current run says hi" in out
        assert "the model said something" not in out
        assert "Resume this session with:" not in out


def test_default_spawn_writes_the_run_start_marker(kanban_home, monkeypatch):
    """Every spawn writes the boundary the readers scope to — ``[kanban-worker-start] run=<id>`` —
    before the child inherits the log FD, so the current run is always attributable."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        kb.claim_task(conn, tid, claimer=f"{kb._claimer_id().split(':', 1)[0]}:w1")
        task = kb.get_task(conn, tid)
        assert task.current_run_id is not None

        class FakeProc:
            pid = 4242

        monkeypatch.setattr(kbd, "_resolve_hermes_argv", lambda: ["hermes"])
        monkeypatch.setattr(kbd, "_restart_safe_worker_argv", lambda _task, cmd: cmd)
        monkeypatch.setattr(kbd.subprocess, "Popen", lambda *a, **k: FakeProc())

        assert kbd._default_spawn(task, str(kanban_home)) == 4242

        log = kb.worker_log_path(tid).read_text(encoding="utf-8")
        assert f"{KANBAN_WORKER_START_MARKER}run={task.current_run_id}" in log


def test_violation_budget_trip_holds_until_operator_unblock(kanban_home):
    """The third consecutive clean exit trips the violation budget and ``recompute_ready``
    must not promote the card back the same tick (``consecutive_failures`` is still below
    ``failure_limit``); ``unblock_task`` lifts the hold."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="loop", assignee="a")
        for i in range(kbd._PROTOCOL_VIOLATION_FAILURE_LIMIT):
            _dead_worker_with_log(conn, tid, 71000 + i, 0)
            kbd.detect_crashed_workers(conn)
            kb.recompute_ready(conn, failure_limit=10)
        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.consecutive_failures < 10

        kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        kb.recompute_ready(conn, failure_limit=10)
        assert kb.get_task(conn, tid).status == "ready"


def test_plain_budget_trip_still_auto_recovers(kanban_home):
    """A unified-budget trip carries no ``sticky`` marker, so the two recovery paths on main
    survive: raising the dispatcher ``failure_limit`` past the counter promotes the card, and
    ``assign_task`` to a fresh profile (counter reset by design) promotes it too."""
    with kbc.connect() as conn:
        tids = [kb.create_task(conn, title=t, assignee="a") for t in ("raise-limit", "reassign")]
        for tid in tids:
            for i in range(2):
                kbd._record_task_failure(
                    conn, tid, error=f"boom{i}", outcome="crashed", failure_limit=2,
                    release_claim=False, end_run=False,
                )
            assert kb.get_task(conn, tid).status == "blocked"
        assert kb.recompute_ready(conn, failure_limit=2) == 0

        assert kb.recompute_ready(conn, failure_limit=5) == 2
        assert kb.get_task(conn, tids[0]).status == "ready"

        for i in range(2):
            kbd._record_task_failure(
                conn, tids[1], error=f"again{i}", outcome="crashed", failure_limit=2,
                release_claim=False, end_run=False,
            )
        assert kb.get_task(conn, tids[1]).status == "blocked"
        kb.assign_task(conn, tids[1], "other-profile")
        assert kb.recompute_ready(conn, failure_limit=2) == 1
        assert kb.get_task(conn, tids[1]).status == "ready"


def test_exit_single_query_writes_trailer_only_for_kanban_workers(monkeypatch, capsys):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    with pytest.raises(SystemExit) as exc:
        exit_single_query(1)
    assert exc.value.code == 1
    assert KANBAN_WORKER_EXIT_TRAILER not in capsys.readouterr().err

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_1")
    with pytest.raises(SystemExit) as exc:
        exit_single_query(kb.KANBAN_RATE_LIMIT_EXIT_CODE)
    assert exc.value.code == kb.KANBAN_RATE_LIMIT_EXIT_CODE
    assert f"{KANBAN_WORKER_EXIT_TRAILER}{kb.KANBAN_RATE_LIMIT_EXIT_CODE}" in capsys.readouterr().err
