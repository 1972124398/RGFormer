"""Lightweight, shared CLI failure reporting (no numerical dependencies)."""
from __future__ import annotations

import sys


def report_failure(operation: str, exc: BaseException) -> int:
    if isinstance(exc, KeyboardInterrupt):
        detail = str(exc)
        print(f"RGFormer: {operation} cancelled" + (f": {detail}" if detail else ""),
              file=sys.stderr)
        code = 130
    else:
        print(f"RGFormer: {operation}: {type(exc).__name__}: {exc}", file=sys.stderr)
        code = 1
    for note in getattr(exc, "__notes__", ()):
        print(note, file=sys.stderr)
    return code
