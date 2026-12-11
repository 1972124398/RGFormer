"""RGFormer training CLI (DESIGN §10.1). New run or full resume."""

import argparse
from rgformer.cli import (CONFIG_HELP, PATH_HELP, add_path, device_argument,
                          make_parser, report_failure)


def build_parser() -> argparse.ArgumentParser:
    parser = make_parser(
        "Train RGFormer from an indexed database, or resume its original run.",
        epilog=PATH_HELP + """
Paths in YAML are based on the YAML directory. Quote paths containing spaces.
Devices and AMP are explicit: no automatic CPU fallback.

Windows PowerShell (from the project directory):
  & $py train.py --config "config.local.yaml" --output "runs/new run"
  & $py train.py --config "configs/smoke.yaml" --device cpu --ema-device cpu --output "runs/cpu smoke"
  & $py train.py --config "config.local.yaml" --validation-database "D:/validation/index.sqlite3"
  & $py train.py --resume "runs/new run/resume.pt"

Resume uses the original directory, saved configuration, devices, database
identities, optimizer, EMA, random states and remaining stage budgets.
No new-run overrides are allowed. last.pt and best.pt are deployment files.
Exit codes: 0 completed, 1 execution failure, 2 invalid arguments, 130 cancelled.
""")
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.allow_abbrev = False
    source = parser.add_mutually_exclusive_group(required=True)
    add_path(source, "--config", help=CONFIG_HELP + " Start a new run.")
    add_path(source, "--resume", help="Continue the original run from its complete resume.pt.")
    overrides = parser.add_argument_group("new-run overrides (only with --config)")
    add_path(overrides, "--output",
             help="Override train.output with a new, empty run directory.")
    add_path(overrides, "--validation-database",
             help="Override data.validation_database with a distinct validation snapshot.")
    overrides.add_argument("--device", type=device_argument, metavar="DEVICE",
                           help="Override train.device (cpu, cuda, or cuda:N).")
    overrides.add_argument("--ema-device", type=device_argument, metavar="DEVICE",
                           help="Override train.ema.device independently; does not enable EMA.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides = ("output", "validation_database", "device", "ema_device")
    if args.resume is not None:
        supplied = ["--" + name.replace("_", "-") for name in overrides
                    if getattr(args, name) is not None]
        if supplied:
            parser.error(", ".join(supplied) + " cannot be used with --resume")
    try:
        from rgformer.training import run_training, resume_training
        if args.resume is not None:
            resume_training(resume=args.resume)
        else:
            run_training(config=args.config, output=args.output,
                         validation_database=args.validation_database,
                         device=args.device, ema_device=args.ema_device)
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("training", exc)
    return 0


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    raise SystemExit(main())
