"""Publish opt-in pytest summaries to the benchmark ledger."""

import os
from time import monotonic

import pytest

def pytest_sessionstart(session):
    flag = os.environ.get("SENGI_TEST_LEDGER")
    if flag is None:
        return
    if flag not in {"full", "targeted"}:
        raise pytest.UsageError("SENGI_TEST_LEDGER must be 'full' or 'targeted'")
    from benchmarks.ledger import record_path

    session.sengi_ledger = record_path(), flag, monotonic()


def pytest_sessionfinish(session, exitstatus):
    record = getattr(session, "sengi_ledger", None)
    if record is None:
        return
    from benchmarks.results import digest, write_json

    path, scope, started = record
    selected = [item.nodeid for item in session.items]
    reporter = session.config.pluginmanager.getplugin("terminalreporter")
    stats = reporter.stats if reporter else {}
    summary = {
        "scope": scope,
        "duration_s": monotonic() - started,
        "exit_status": int(exitstatus),
        "passed": len(stats.get("passed", ())),
        "failed": len(stats.get("failed", ())) + len(stats.get("error", ())),
        "skipped": len(stats.get("skipped", ())),
        "selected_count": len(selected),
    }
    write_json(path / "tests" / f"{scope}-{digest(selected)[:12]}.json",
               {"summary": summary, "selected_tests": selected})
