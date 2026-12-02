"""RGFormer training CLI (DESIGN §10.1). A new run only."""

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RGFormer from an indexed database.")
    parser.add_argument("--config", required=True, type=Path, help="Training YAML.")
    parser.add_argument("--output", type=Path, help="Override training output directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from rgformer.cli import report_failure
    try:
        from rgformer.training import run_training
        run_training(config=args.config, output=args.output)
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("training", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
