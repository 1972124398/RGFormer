"""Standard-library CLI helpers; --help and --version require no numerical packages."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from . import __version__
from .device import normalize_device_name


def add_version(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--version", action="version", version=f"RGFormer {__version__}")


def make_parser(description: str, *, epilog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, epilog=epilog)
    add_version(parser)
    return parser


PATH_HELP = "Relative command-line paths are based on the current working directory."
CONFIG_HELP = "YAML file; paths inside YAML are relative to that file."
OUTPUT_HELP = "Result directory; existing RGFormer results are never overwritten."
WEIGHTS_HELP = "For last only: raw (default) or EMA; omit for best."
THRESHOLD_HELP = "Override the saved EOS threshold (0 < value < 1)."
TIMEOUT_HELP = "Positive seconds, a runtime failure guard, not a generation limit."
DEVICE_HELP = "Explicit cuda:N or cpu for diagnostics; no automatic CPU fallback."


def add_path(parser, flag, *, help, required=False, **kwargs):
    parser.add_argument(flag, type=Path, help=help, required=required, **kwargs)


def probability(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a finite number in (0, 1)") from None
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError("expected a finite number in (0, 1)")
    return value


def positive_seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected finite positive seconds") from None
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("expected finite positive seconds")
    return value


def positive_int(text: str) -> int:
    return _integer(text, 1)


def nonnegative_int(text: str) -> int:
    return _integer(text, 0)


def _integer(text: str, minimum: int) -> int:
    try:
        value = int(text)
    except ValueError:
        value = minimum - 1
    if value < minimum:
        adjective = "positive" if minimum == 1 else "nonnegative"
        raise argparse.ArgumentTypeError(f"expected a {adjective} integer")
    return value


def device_argument(text: str) -> str:
    """Parse explicit CPU/CUDA syntax without importing Torch.

    Hardware availability, device index and AMP compatibility are checked
    by the actual execution backend, not the CLI.
    """
    try:
        return normalize_device_name(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def add_deployment_device(parser, *, default=None):
    parser.add_argument("--device", type=device_argument, default=default,
                        metavar="DEVICE", help=DEVICE_HELP + " Defaults to cuda:0.")


def add_generation_options(parser, *, timeout: bool = False):
    parser.add_argument("--weights", choices=("raw", "ema"), default=None,
                        help=WEIGHTS_HELP)
    parser.add_argument("--eos-threshold", type=probability, default=None,
                        help=THRESHOLD_HELP)
    if timeout:
        parser.add_argument("--timeout-seconds", type=positive_seconds,
                            default=None, help=TIMEOUT_HELP)


def _failure_hint(exc: BaseException) -> str | None:
    """Only advise on errors actually raised; no speculative import or device probe."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ImportError):
            module = (exc.name or "").split(".", 1)[0]
            if module == "torch":
                return ("Check PyTorch in this Python environment. Install the official "
                        "torch==2.10.0 wheel for your device as described in README.md.")
            if module in {"numpy", "scipy", "yaml", "tensorboard", "plyfile"}:
                return ("Check dependencies in this Python environment: "
                        "python -m pip install -r requirements.txt (from the RGFormer directory).")
        if isinstance(exc, FileNotFoundError):
            return ("Check the named path. CLI paths use the working directory; "
                    "data.database, data.validation_database and train.output in YAML "
                    "use the YAML directory.")
        if (getattr(exc, "winerror", None) == 1455
                or (isinstance(exc, RuntimeError) and "[winerror 1455]" in str(exc).lower())):
            return ("Windows system commit memory is insufficient (WinError 1455). "
                    "This is not a CUDA VRAM diagnosis. Check system commit and actual "
                    "worker/prefetch resources; explicitly adjust the local YAML if needed. "
                    "RGFormer does not change system settings or discard input points.")
        if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (126, 127, 193, 1114):
            return ("A Windows native library failed to load. Check the installed wheel, "
                    "Python architecture and runtime/driver requirements in README.md.")
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return None


def _write_console(message: str, stream, *, flush: bool = False) -> bool:
    """Write a diagnostic without changing the process's stream encoding.

    A legacy Windows redirect/code page may not encode a Unicode pathname.
    Retry only an encoding failure with backslash-escaped unavailable
    characters; durable UTF-8 reports always retain the original text.
    """
    if stream is None:
        return False
    try:
        print(message, file=stream, flush=flush)
        return True
    except UnicodeEncodeError as exc:
        try:
            encoding = getattr(stream, "encoding", None) or exc.encoding or "ascii"
            escaped = message.encode(encoding, errors="backslashreplace").decode(encoding)
            print(escaped, file=stream, flush=flush)
            return True
        except (OSError, ValueError, LookupError):
            return False
    except (OSError, ValueError):
        return False


def print_result(message: str, *, error: bool = False, flush: bool = False) -> None:
    """A convenience terminal message, not a publication or a success boundary."""
    _write_console(message, sys.stderr if error else sys.stdout, flush=flush)


def report_failure(operation: str, exc: BaseException) -> int:
    if isinstance(exc, KeyboardInterrupt):
        detail = str(exc)
        print_result(f"RGFormer: {operation} cancelled" + (f": {detail}" if detail else ""),
                     error=True)
        code = 130
    else:
        print_result(f"RGFormer: {operation}: {type(exc).__name__}: {exc}", error=True)
        hint = _failure_hint(exc)
        if hint:
            print_result(f"Hint: {hint}", error=True)
        code = 1
    for note in getattr(exc, "__notes__", ()):
        print_result(note, error=True)
    return code


def run_with_console_cancellation(main, operation: str) -> int:
    """Script-only signal policy; embedded main() callers supply their own callback."""
    import signal

    requested = False

    def on_interrupt(signum, frame):
        nonlocal requested
        if requested:
            raise KeyboardInterrupt
        requested = True

    previous = signal.signal(signal.SIGINT, on_interrupt)
    try:
        return main(cancelled=lambda: requested)
    except KeyboardInterrupt as exc:
        return report_failure(operation, exc)
    finally:
        signal.signal(signal.SIGINT, previous)
