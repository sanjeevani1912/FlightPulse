"""Small helpers shared by all scripts: logging with timestamps, a timer, and a check recorder."""
import sys
import time
from contextlib import contextmanager

import pandas as pd


def log(msg: str = "") -> None:
    """Print a timestamped line and flush immediately so background logs stay current."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@contextmanager
def timed(name: str):
    """Time a block of code and log how long it took (we report real run times, not guesses)."""
    start = time.time()
    log(f"START {name}")
    try:
        yield
    finally:
        log(f"DONE  {name} in {time.time() - start:.1f} s")


class QualityReport:
    """Collects data-quality checks. n_flagged = rows that BREAK a rule (0 is ideal)."""

    def __init__(self):
        self.rows = []

    def record(self, section, check, n_flagged, n_checked=None, note=""):
        n_flagged = int(n_flagged)
        n_checked = int(n_checked) if n_checked is not None else None
        pct = 100 * n_flagged / n_checked if n_checked else None
        self.rows.append(dict(section=section, check=check, n_flagged=n_flagged, n_checked=n_checked,
                              pct_flagged=None if pct is None else round(pct, 4), note=note))
        tag = "OK  " if n_flagged == 0 else "FLAG"
        extra = f" of {n_checked:,} ({pct:.3f}%)" if n_checked else ""
        log(f"[{tag}] {check}: {n_flagged:,}{extra}")

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def need(path, hint: str = ""):
    """Stop with a clear message if an input file from an earlier step is missing."""
    if not path.exists():
        log(f"MISSING INPUT: {path}. {hint}")
        sys.exit(1)
