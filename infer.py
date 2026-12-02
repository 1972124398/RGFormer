"""RGFormer independent inference CLI (DESIGN §10.1)."""

import argparse
import math
from pathlib import Path
import sys


def probability(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number in (0, 1)") from exc
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError("expected a finite number in (0, 1)")
    return value


def positive_seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected positive seconds") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("expected finite positive seconds")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate thin plates from normalized TXT XYZ.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", choices=("raw", "ema"), default=None,
                        help="Select last-file weights only; omitted uses raw for last.")
    parser.add_argument("--eos-threshold", type=probability, default=None)
    parser.add_argument("--timeout-seconds", type=positive_seconds, default=None,
                        help="Runtime failure guard, not a generation limit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from rgformer.cli import report_failure
    try:
        from rgformer.model import run_inference
        result = run_inference(
            checkpoint=args.checkpoint,
            input_path=args.input,
            output=args.output,
            weights=args.weights,
            eos_threshold=args.eos_threshold,
            timeout_seconds=args.timeout_seconds,
        )
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("inference", exc)
    if not result.normal_eos:
        detail = f": {result.error_message}" if result.error_message else ""
        print(f"RGFormer: generation {result.termination}{detail}; "
              f"{result.plate_count} accepted plates exported for diagnosis",
              file=sys.stderr)
        return 130 if result.termination == "cancelled" else 1
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
