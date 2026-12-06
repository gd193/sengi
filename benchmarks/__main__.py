"""Run the benchmark CLI with wall-clock budgets for experiments and the full suite."""

from time import monotonic

if __name__ == "__main__":
    started = monotonic()
    from benchmarks.cli import main

    raise SystemExit(main(started=started))
