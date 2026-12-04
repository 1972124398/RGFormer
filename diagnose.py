"""Independent RGFormer performance and learning diagnostics (no formal best or weights)."""
from __future__ import annotations

from rgformer.cli import (CONFIG_HELP, DEVICE_HELP, OUTPUT_HELP, PATH_HELP, TIMEOUT_HELP,
                          add_generation_options, add_path, add_version, make_parser,
                          nonnegative_int as _nonnegative_int, positive_int as _positive_int,
                          positive_seconds as _positive_float, probability as _probability,
                          print_result, report_failure)


def build_parser():
    parser = make_parser(__doc__, epilog=PATH_HELP)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train", help="fresh real stage-prefix update measurement")
    learning = modes.add_parser("learn", help="real 1–3 object raw learning and complete fixed geometry evaluation")
    inference = modes.add_parser("infer", help="real saved checkpoint measurement")

    for mode in (training, learning, inference):
        add_version(mode)
        add_path(mode, "--output", required=True, help=OUTPUT_HELP)
        mode.add_argument("--device", default="cuda:0" if mode is inference else None,
                          help=DEVICE_HELP + (" Defaults to cuda:0." if mode is inference
                                               else " Defaults to train.device in YAML."))
    for mode in (training, learning):
        add_path(mode, "--config", required=True, help=CONFIG_HELP)
        mode.add_argument("--ema-device", help="Explicit EMA device; defaults to train.ema.device in YAML.")

    training.add_argument("--stage-index", type=_nonnegative_int, default=0,
                          help="Zero-based configured stage; starts fresh, without inherited weights.")
    training.add_argument("--updates", type=_positive_int, default=1,
                          help="Actual prefix of that stage's update budget (default: 1).")
    training.add_argument("--skip-generation", action="store_true",
                          help="Measure training only, without autonomous generation.")
    training.add_argument("--infer-sample-index", type=_nonnegative_int,
                          help="Defaults to last actually drawn training sample.")
    training.add_argument("--timeout-seconds", type=_positive_float, help=TIMEOUT_HELP)

    add_path(inference, "--checkpoint", required=True, help="Saved last/best checkpoint.")
    add_path(inference, "--input", required=True, dest="input_path",
             help="Normalized three-column XYZ text file.")
    add_generation_options(inference, timeout=True)

    for mode in (training, inference):
        mode.add_argument("--profile-sdpa", action="store_true",
                          help="Opt-in actual SDPA operator observation (first selected "
                               "encode/backward and first decode step); timing perturbed.")
    return parser


def _print_learning_observation(observation):
    """Show every fixed identity and the preceding actual training window."""
    metrics = observation["metrics"]
    window = observation["training_window"]
    message = (
        f"learn update={observation['global_update']} raw "
        f"scored_nonempty_EOS={metrics['nonempty_completion_count']}/{metrics['sample_count']} "
        f"mean_C/Q/F={metrics['mean_c']:.4f}/{metrics['mean_q']:.4f}/{metrics['mean_f']:.4f} "
        f"count_fewer/equal/more={metrics['prediction_fewer_count']}/"
        f"{metrics['prediction_equal_count']}/{metrics['prediction_more_count']} "
        f"failed_or_unscored={metrics['failure_count']}"
    )
    if window is not None:
        train = window["last_metrics"]
        message += (
            f" | pre-step update={window['last_update']} "
            f"Plate={train['loss_plate']:.6g} EOS={train['loss_eos']:.6g} "
            f"matched_thickness_MAE={train['thickness_mae_normalized']:.6g} "
            f"grad_norm={window['last_grad_norm']:.6g} "
            f"lr={window['last_base_lr']:.6g}"
        )
    print_result(message, flush=True)
    for sample in observation["samples"]:
        distance = sample["mean_normalized_distance"]
        distance_text = "n/a" if distance is None else f"{distance:.6g}"
        count = sample["prediction_count"]
        if count is None:
            boards = "n/a"
        elif sample["termination"] != "eos":
            boards = f"{count} (failed prefix)"
        else:
            boards = str(count)
        print_result(
            f"  index={sample['sample_index']} id={sample['sample_id']} "
            f"termination={sample['termination']} geometry={sample['geometry_status']} "
            f"plates={boards}/{sample['reference_count']} "
            f"C/Q/F={sample['C']:.4f}/{sample['Q']:.4f}/{sample['F']:.4f} "
            f"normalized_distance={distance_text}", flush=True)


def main(argv=None):
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    mode = args.pop("mode")
    output = args["output"]
    try:
        from rgformer.diagnostics import (run_training_diagnostic, run_inference_diagnostic,
                                          run_learning_diagnostic)
        runner = {"train": run_training_diagnostic, "infer": run_inference_diagnostic,
                  "learn": run_learning_diagnostic}[mode]
        if mode == "learn":
            args["on_observation"] = _print_learning_observation
        report = runner(**args)
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("diagnostic", exc)
    status = report["status"]
    result_path = output / "performance.json"
    if status != "completed":
        print_result(f"RGFormer diagnostic: {status}; see {result_path}", error=True)
        return 1
    print_result(f"RGFormer diagnostic: completed; see {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
