"""RGFormer independent evaluation CLI (DESIGN §10.1). JSON and checkpoint scoring use the shared geometry evaluator."""

import argparse
import math
from pathlib import Path


def probability(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number in (0, 1)") from exc
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError("expected a finite number in (0, 1)")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint or paired geometry JSON.")
    parser.add_argument("--config", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--prediction", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--export-reference", action="store_true",
                        help="Optionally export reference.ply in JSON evaluation only.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", choices=("raw", "ema"), default=None)
    parser.add_argument("--eos-threshold", type=probability, default=None)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.checkpoint is not None:
        if args.reference is not None or args.export_reference:
            parser.error("--reference and --export-reference are only valid with --prediction")
    else:
        if args.reference is None:
            parser.error("--prediction requires --reference")
        if args.weights is not None or args.eos_threshold is not None:
            parser.error("--weights and --eos-threshold require --checkpoint")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from rgformer.cli import report_failure
    try:
        if args.checkpoint is not None:
            from rgformer.training import run_checkpoint_evaluation

            run_checkpoint_evaluation(
                config=args.config, checkpoint=args.checkpoint, output=args.output,
                weights=args.weights, eos_threshold=args.eos_threshold,
            )
        else:
            from rgformer.metrics import run_json_evaluation

            run_json_evaluation(
                config=args.config, prediction=args.prediction,
                reference=args.reference, output=args.output,
                export_reference=args.export_reference,
            )
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("evaluation", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
