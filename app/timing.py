"""
Tiny stage timer. Wrap a slow step in `with timed("label"):` and a line like

    [timing] evaluate_answer: 4.21s

is printed to the server console. Used to see *where* per-answer latency
actually goes on a given machine (LLM call vs embedding lookup vs report)
instead of guessing. Set TIMING=0 to silence it.
"""

import os
import time
from contextlib import contextmanager

ENABLED = os.getenv("TIMING", "1") != "0"


@contextmanager
def timed(label: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        if ENABLED:
            print(f"[timing] {label}: {time.perf_counter() - start:.2f}s", flush=True)
