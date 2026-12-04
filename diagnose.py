"""Independent RGFormer performance diagnostics (no formal best or weights)."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from rgformer.cli import report_failure


def _positive_float(value):
    try:
        n = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a finite positive number") from None
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return n


def _positive_int(value):
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive integer") from None
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _nonnegative_int(value):
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a nonnegative integer") from None
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def _probability(value):
    n = _positive_float(value)
    if n >= 1:
        raise argparse.ArgumentTypeError("expected a probability in (0,1)")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train", help="fresh real stage-prefix update measurement")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--stage-index", type=_nonnegative_int, default=0)
    training.add_argument("--updates", type=_positive_int, default=1)
    training.add_argument("--ema-device", help="explicit diagnostic EMA device override")
    training.add_argument("--skip-generation", action="store_true")
    training.add_argument("--infer-sample-index", type=_nonnegative_int,
                          help="defaults to last actually drawn training sample")
    learning = modes.add_parser("learn", help="real S=1 raw learning and fixed geometry evaluation")
    learning.add_argument("--config", type=Path, required=True)
    learning.add_argument("--output", type=Path, required=True)
    learning.add_argument("--device", help="explicit device override; no automatic fallback")
    learning.add_argument("--ema-device", help="explicit diagnostic EMA device override")
    inference = modes.add_parser("infer", help="real saved checkpoint measurement")
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--input", type=Path, required=True, dest="input_path")
    inference.add_argument("--weights", choices=("raw", "ema"))
    inference.add_argument("--eos-threshold", type=_probability)
    for mode in (training, inference):
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--device", default=None if mode is training else "cuda:0",
                          help="explicit device; CPU diagnostic only, no automatic fallback")
        mode.add_argument("--timeout-seconds", type=_positive_float)
        mode.add_argument("--profile-sdpa", action="store_true",
                          help="opt-in actual SDPA operator observation (first selected encode/backward and first decode step); timing perturbed")
    args = vars(parser.parse_args(argv))
    mode = args.pop("mode")
    try:
        from rgformer.diagnostics import (run_training_diagnostic, run_inference_diagnostic,
                                          run_learning_diagnostic)
        runner = {"train": run_training_diagnostic, "infer": run_inference_diagnostic,
                  "learn": run_learning_diagnostic}[mode]
        report = runner(**args)
        if report["status"] != "completed":
            print("RGFormer diagnostic: generation did not reach EOS; see performance.json")
            return 1
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("diagnostic", exc)


if __name__ == "__main__":
    raise SystemExit(main())
