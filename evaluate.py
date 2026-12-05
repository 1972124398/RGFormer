"""RGFormer independent evaluation CLI (DESIGN §10.1). JSON and checkpoint scoring use the shared geometry evaluator."""

import argparse
from time import perf_counter

from rgformer.cli import (OUTPUT_HELP, PATH_HELP, add_deployment_device,
                          add_generation_options, add_path, make_parser,
                          print_result, report_failure)


def build_parser() -> argparse.ArgumentParser:
    parser = make_parser("Evaluate a checkpoint (CUDA:0 by default) or paired geometry JSON on CPU.",
                         epilog=PATH_HELP + " Checkpoint evaluation uses the saved rules; "
                         "JSON evaluation uses only the YAML evaluation section.")
    add_path(parser, "--config", required=True,
             help="YAML: data.database for checkpoint mode; evaluation rules for JSON mode.")
    mode = parser.add_mutually_exclusive_group(required=True)
    add_path(mode, "--checkpoint", help="Saved last/best checkpoint (fixed-set evaluation).")
    add_path(mode, "--prediction", help="Prediction JSON (requires --reference).")
    add_path(parser, "--reference", help="Reference geometry JSON; prediction mode only.")
    parser.add_argument("--export-reference", action="store_true",
                        help="Optionally export reference.ply in JSON evaluation only.")
    add_path(parser, "--output", required=True, help=OUTPUT_HELP)
    add_generation_options(parser)
    add_deployment_device(parser)  # None distinguishes omitted from explicit in JSON mode.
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
        if args.weights is not None or args.eos_threshold is not None or args.device is not None:
            parser.error("--weights, --eos-threshold and --device require --checkpoint")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = perf_counter()
    try:
        if args.checkpoint is not None:
            from rgformer.training import run_checkpoint_evaluation

            device = args.device if args.device is not None else "cuda:0"
            print_result(f"RGFormer: checkpoint evaluation on {device}; "
                         f"saved fixed-set rules; checkpoint={args.checkpoint}", flush=True)
            run_checkpoint_evaluation(
                config=args.config, checkpoint=args.checkpoint, output=args.output,
                weights=args.weights, eos_threshold=args.eos_threshold, device=device,
            )
        else:
            from rgformer.metrics import run_json_evaluation

            print_result(f"RGFormer: geometry JSON evaluation on CPU; "
                         f"prediction={args.prediction}", flush=True)
            run_json_evaluation(
                config=args.config, prediction=args.prediction,
                reference=args.reference, output=args.output,
                export_reference=args.export_reference,
            )
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("evaluation", exc)
    print_result(f"RGFormer: evaluation report: {args.output / 'metrics.json'}; "
                 f"wall_seconds={perf_counter() - started:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
