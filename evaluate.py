"""Independent fixed-set and paired-geometry CLI; both use the shared scorer."""

import argparse
from time import perf_counter

from rgformer.cli import (OUTPUT_HELP, PATH_HELP, CONFIG_HELP, add_deployment_device,
                          add_generation_options, add_path, make_parser,
                          print_result, report_failure, run_with_console_cancellation)


def build_parser() -> argparse.ArgumentParser:
    parser = make_parser(
        "Evaluate a checkpoint on a fixed database set (CUDA:0 by default), "
        "or compare two geometry JSON files on CPU.",
        epilog=PATH_HELP + """
Windows PowerShell (from the project directory):
  & $py evaluate.py --checkpoint "runs/my run/best.pt" --database "data/validation/index.sqlite3" --output "runs/validation result"
  & $py evaluate.py --checkpoint "model.pt" --config "eval.yaml" --weights ema --device cpu --output "runs/recheck"
  & $py evaluate.py --prediction "prediction.json" --reference "reference.json" --config "rules.yaml" --export-reference --output "runs/geometry"

Checkpoint mode: supply exactly one of --database or --config (data.database).
All model, sampling, integration, loader and time-guard settings are saved
in the checkpoint; external YAML cannot override them. Same database identity
reuses saved slots; a different identity is external, not proof of independence.
JSON mode: supply --config and --reference; only YAML evaluation rules are used.
Neither mode updates training best. Exit codes: 0 report completed (possibly
with failed samples or a non-EOS prediction), 1 execution/publication failure,
2 invalid arguments, 130 cancellation. Check metrics.json for actual status.
Ctrl+C requests cancellation at a work boundary; a second Ctrl+C interrupts.
""")
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.allow_abbrev = False
    source = parser.add_mutually_exclusive_group(required=True)
    add_path(source, "--config", help=CONFIG_HELP + " Checkpoint: data.database; JSON: evaluation rules.")
    add_path(source, "--database", help="Explicit SQLite index for checkpoint mode; no YAML required.")
    mode = parser.add_mutually_exclusive_group(required=True)
    add_path(mode, "--checkpoint", help="Saved last/best checkpoint (fixed-set evaluation).")
    add_path(mode, "--prediction", help="Prediction JSON (requires --reference).")
    add_path(parser, "--reference", help="Reference geometry JSON; prediction mode only.")
    parser.add_argument("--export-reference", action="store_true",
                        help="Optionally export reference.ply in JSON evaluation only.")
    add_path(parser, "--output", required=True, help=OUTPUT_HELP)
    add_generation_options(parser)
    add_deployment_device(parser)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.checkpoint is not None:
        if args.reference is not None or args.export_reference:
            parser.error("--reference and --export-reference are only valid with --prediction")
    else:
        if args.database is not None:
            parser.error("--database requires --checkpoint; JSON mode requires --config")
        if args.reference is None:
            parser.error("--prediction requires --reference")
        if args.weights is not None or args.eos_threshold is not None or args.device is not None:
            parser.error("--weights, --eos-threshold and --device require --checkpoint")
    return args


def _geometry_summary(report):
    def value(key):
        v = report.get(key)
        if v is None:
            return "null"
        return str(v) if type(v) is int else f"{v:.6g}"

    return (f"geometry={report['geometry_status']} termination={report['termination'] or 'none'} "
            f"plates={report['prediction_plate_count']}/{report['reference_plate_count']} "
            f"C={value('C')} Q={value('Q')} F={value('F')} IoU={value('volume_iou')} "
            f"local={value('reference_equal_coverage')} duplicates={value('duplicate_extra_count')} "
            f"distance={value('mean_distance')} normalized_distance={value('mean_normalized_distance')}")


def main(argv: list[str] | None = None, *, cancelled=None) -> int:
    args = parse_args(argv)
    started = perf_counter()
    try:
        if args.checkpoint is not None:
            from rgformer.evaluation import run_checkpoint_evaluation
            from rgformer.run_logging import format_fixed_summary

            device = args.device if args.device is not None else "cuda:0"
            print_result(f"RGFormer: checkpoint evaluation on {device}; "
                         f"saved fixed-set rules; checkpoint={args.checkpoint}; "
                         + (f"database={args.database}" if args.database is not None
                            else f"database_config={args.config}"), flush=True)
            report = run_checkpoint_evaluation(
                config=args.config, database=args.database,
                checkpoint=args.checkpoint, output=args.output,
                weights=args.weights, eos_threshold=args.eos_threshold, device=device,
                cancelled=cancelled,
            )
            summary = format_fixed_summary(report)
        else:
            from rgformer.metrics import run_json_evaluation

            print_result(f"RGFormer: geometry JSON evaluation on CPU; "
                         f"prediction={args.prediction}", flush=True)
            report = run_json_evaluation(
                config=args.config, prediction=args.prediction,
                reference=args.reference, output=args.output,
                export_reference=args.export_reference, cancelled=cancelled,
            )
            summary = _geometry_summary(report)
        print_result(f"RGFormer: {summary}; protocol={report['evaluation_protocol']}; "
                     f"protocol_relation={report['protocol_relation']}; "
                     f"protocol_differences={','.join(report['protocol_differences']) or 'none'}")
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("evaluation", exc)
    print_result(f"RGFormer: evaluation report: {args.output / 'metrics.json'}; "
                 f"wall_seconds={perf_counter() - started:.3f}")
    return 0


def _command_line() -> int:
    from multiprocessing import freeze_support
    freeze_support()
    return run_with_console_cancellation(main, "evaluation")


if __name__ == "__main__":
    raise SystemExit(_command_line())
