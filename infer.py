"""RGFormer independent inference CLI (DESIGN §10.1)."""

import argparse
from time import perf_counter

from rgformer.cli import (OUTPUT_HELP, PATH_HELP, add_deployment_device,
                          add_generation_options, add_path, make_parser,
                          print_result, report_failure)


def build_parser() -> argparse.ArgumentParser:
    parser = make_parser("Generate thin plates from one TXT scan or a directory (CUDA:0 by default).",
                         epilog=PATH_HELP + " No database, reference or automatic CPU fallback.")
    add_path(parser, "--checkpoint", required=True, help="Saved last/best checkpoint.")
    mode = parser.add_mutually_exclusive_group(required=True)
    add_path(mode, "--input", help="One normalized three-column XYZ text file.")
    add_path(mode, "--input-dir",
             help="Direct TXT scan files (nonrecursive); load the checkpoint once. "
                  "Requires a new or empty output directory.")
    add_path(parser, "--output", required=True, help=OUTPUT_HELP)
    add_generation_options(parser, timeout=True)
    add_deployment_device(parser, default="cuda:0")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = perf_counter()
    try:
        if args.input_dir is not None:
            from rgformer.inference import run_batch_inference

            print_result(f"RGFormer: batch inference on {args.device}; "
                         f"checkpoint={args.checkpoint}; input_dir={args.input_dir}", flush=True)
            report = run_batch_inference(
                checkpoint=args.checkpoint, input_dir=args.input_dir, output=args.output,
                weights=args.weights, eos_threshold=args.eos_threshold,
                timeout_seconds=args.timeout_seconds, device=args.device,
            )
            success = report["status"] == "completed" and report["failed_count"] == 0
            failure = report["failure"]
            detail = f"; {failure['error_message']}" if failure is not None else ""
            print_result(
                f"RGFormer: batch {report['status']}; "
                f"EOS={report['eos_count']}/{report['sample_count']}; "
                f"nonempty_EOS={report['nonempty_eos_count']}; "
                f"failed={report['failed_count']}; not_attempted={report['not_attempted_count']}; "
                f"wall_seconds={perf_counter() - started:.3f}{detail}; "
                f"see {args.output / 'batch.json'}", error=not success)
            return 130 if report["status"] == "cancelled" else (0 if success else 1)

        from rgformer.model import run_inference
        print_result(f"RGFormer: inference on {args.device}; checkpoint={args.checkpoint}; "
                     f"input={args.input}", flush=True)
        result = run_inference(
            checkpoint=args.checkpoint,
            input_path=args.input,
            output=args.output,
            weights=args.weights,
            eos_threshold=args.eos_threshold,
            timeout_seconds=args.timeout_seconds,
            device=args.device,
        )
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("inference", exc)
    if not result.normal_eos:
        detail = f": {result.error_message}" if result.error_message else ""
        print_result(f"RGFormer: generation {result.termination}{detail}; "
                     f"{result.plate_count} accepted plates exported for diagnosis; "
                     f"generation_seconds={result.elapsed_seconds:.3f}; "
                     f"wall_seconds={perf_counter() - started:.3f}; "
                     f"see {args.output / 'run.json'}", error=True)
        return 130 if result.termination == "cancelled" else 1
    print_result(f"RGFormer: EOS, {result.plate_count} plates; "
                 f"generation_seconds={result.elapsed_seconds:.3f}; "
                 f"wall_seconds={perf_counter() - started:.3f}; "
                 f"see {args.output / 'run.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
