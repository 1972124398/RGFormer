"""RGFormer training CLI (DESIGN §10.1). A new run only."""

import argparse
from rgformer.cli import CONFIG_HELP, PATH_HELP, add_path, make_parser, report_failure


def build_parser() -> argparse.ArgumentParser:
    parser = make_parser("Train RGFormer from an indexed database (new run only).",
                         epilog=PATH_HELP + " CUDA or explicitly configured CPU; no fallback.")
    add_path(parser, "--config", required=True, help=CONFIG_HELP)
    add_path(parser, "--output",
             help="Override train.output with a new, empty run directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from rgformer.training import run_training
        run_training(config=args.config, output=args.output)
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("training", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
