"""Independent RGFormer performance and learning diagnostics (no formal best or weights)."""
from __future__ import annotations

import sys

from rgformer.cli import (CONFIG_HELP, DEVICE_HELP, OUTPUT_HELP, PATH_HELP, TIMEOUT_HELP,
                          add_generation_options, add_path, add_version, make_parser,
                          nonnegative_int as _nonnegative_int, positive_int as _positive_int,
                          positive_seconds as _positive_float, device_argument,
                          print_result, report_failure, run_with_console_cancellation)


def build_parser():
    parser = make_parser(__doc__, epilog=PATH_HELP)
    parser.allow_abbrev = False
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train", help="fresh real stage-prefix update measurement")
    learning = modes.add_parser("learn", help="real 1–3 object raw learning and complete fixed geometry evaluation")
    inference = modes.add_parser(
        "infer", help="real saved checkpoint measurement",
        epilog="First Ctrl+C requests cancellation at a generation work boundary; "
               "a second Ctrl+C interrupts immediately. See performance.json for "
               "actual termination and accepted ADD count. Exit: 0 completed, "
               "1 failed, 2 invalid arguments, 130 cancelled.")

    for mode in (training, learning, inference):
        mode.allow_abbrev = False
        add_version(mode)
        add_path(mode, "--output", required=True, help=OUTPUT_HELP)
        mode.add_argument("--device", type=device_argument,
                          default="cuda:0" if mode is inference else None,
                          help=DEVICE_HELP + (" Defaults to cuda:0." if mode is inference
                                               else " Defaults to train.device in YAML."))
    for mode in (training, learning):
        add_path(mode, "--config", required=True, help=CONFIG_HELP)
        mode.add_argument("--ema-device", type=device_argument,
                          help="Explicit EMA device; defaults to train.ema.device in YAML.")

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
        mode.add_argument("--geometry-positions", action="store_true",
                          help="Include actual valid Stem/Encoder XYZ and source identities, "
                               "fine/coarse memory XYZ and initial/per-layer structure references "
                               "in performance.json; extra diagnostic copies.")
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
            f"matched_corner_MAE={train['corner_mae_normalized']:.6g} "
            f"matched_corner_rel={train['corner_mae_relative']:.6g} "
            f"matched_thickness_MAE={train['thickness_mae_normalized']:.6g} "
            f"matched_thickness_rel={train['thickness_mae_relative']:.6g} "
            f"grad_norm={window['last_grad_norm']:.6g} "
            f"grad_tensors={window['last_grad_tensor_count']}/{window['last_trainable_tensor_count']} "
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


def _print_geometry_resources(row):
    for encoding in row["geometry_encodings"]:
        layout = encoding["stem_layout"]
        reduction = encoding["point_aggregation"]
        if layout is None:
            continue
        draw = encoding["draw_ordinal"]
        levels = " ".join(
            f"{'stem' if level['stage_index'] is None else 'enc' + str(level['stage_index'])}="
            f"{'/'.join(str(obj['valid_tokens']) for obj in level['objects'])}/{level['capacity']}"
            for level in encoding["levels"])
        aggregated = reduction["aggregated_records"] if reduction is not None else "n/a"
        observation = encoding.get("observation_memory")
        structure = encoding.get("structure_memory")
        if observation is not None:
            levels += " " + " ".join(
                f"{bank['name']}="
                f"{'/'.join(str(obj['valid_tokens']) for obj in bank['objects'])}/{bank['capacity']}"
                for bank in observation["banks"])
        if structure is not None and structure["output"] is not None:
            output = structure["output"]
            levels += (
                f" structure={'/'.join(str(obj['valid_tokens']) for obj in output['objects'])}"
                f"/{output['capacity']}")
        print_result(
            f"    geometry encoding={encoding['encoding_ordinal']} "
            f"draw={draw if draw is not None else 'n/a'} "
            f"raw={layout['valid_raw_points']} aggregated={aggregated} "
            f"leaves={layout['leaf_count']} {levels}"
            + ("" if encoding["complete"] else " (incomplete)"))


def _print_training_resources(report):
    """Summarize completed real windows from the published measurement report.

    Host scope times overlap, and CUDA stream elapsed is not kernel time.
    Rendering only after report publication adds no measured CUDA work.
    """
    train = report["stage_config"]["train"]
    checkpoint = train["checkpoint"]
    print_result(
        f"train resources: device={report['execution_device']['device']} "
        f"amp={train['amp']} parameters={report['model']['parameters']:,} "
        f"batch={train['batch_size']} accum={train['accum_steps']} "
        f"checkpoint(enc/struct/dec)={checkpoint['encoder']}/"
        f"{checkpoint['structure']}/{checkpoint['decoder']}")
    measurements = {row["name"]: row for row in report["measurements"]}
    phases = (
        ("data_wait", "train.data_wait"),
        ("stem_geometry", "stem.static_geometry"), ("stem_points", "stem.point_aggregation"),
        ("encode", "train.encode"),
        ("decode", "train.decode"), ("match", "train.match"),
        ("cost_matrix", "match.cost_matrix"), ("hungarian", "match.hungarian"),
        ("matched_recompute", "match.matched_recompute"),
        ("backward", "train.backward"), ("adamw", "train.adamw"),
        ("ema", "train.weight_ema"),
    )
    for i, update in enumerate(report["completed_updates"], 1):
        row = measurements[f"training_update_{i}"]
        samples = row["samples"]
        ns = [s["reference_plate_count"] for s in samples]
        raw = [s["input_point_count"] for s in samples]
        metrics = update["metrics"]
        print_result(
            f"  update={update['global_update']} wall={row['wall_seconds']:.3f}s "
            f"draws={update['window_samples']} micro_batches={update['window_micro_batches']} "
            f"reference_N={min(ns)}..{max(ns)} (sum={sum(ns)}) "
            f"input_points={min(raw)}..{max(raw)} "
            f"loss={metrics['loss']:.6g} Plate={metrics['loss_plate']:.6g} "
            f"EOS={metrics['loss_eos']:.6g} "
            f"corner_MAE={metrics['corner_mae_normalized']:.6g} "
            f"thickness_rel={metrics['thickness_mae_relative']:.6g} "
            f"grad_norm={update['grad_norm']:.6g} "
            f"grad_tensors={update['grad_tensor_count']}/{update['trainable_tensor_count']} "
            f"lr={update['base_lr']:.6g} ema_updated={update['ema_updated']}")
        _print_geometry_resources(row)
        for key, label in (("host_seconds", "host scopes"),
                           ("device_stream_seconds", "CUDA stream scopes")):
            values = [(short, row["timings"][phase][key])
                      for short, phase in phases if phase in row["timings"]
                      and row["timings"][phase][key] is not None]
            if values:
                print_result(f"    {label} (overlap; do not sum): " +
                             " ".join(f"{name}={seconds:.3f}s" for name, seconds in values))
        memory = row["cuda_memory"]
        if memory is None:
            print_result("    CUDA allocator memory: n/a (CPU interval)")
        else:
            # Only report the measured allocator and device, not total GPU usage.
            mib = 1024 ** 2
            print_result(
                "    CUDA allocator MiB: "
                f"allocated baseline/peak={memory['baseline_allocated_bytes']/mib:.1f}/"
                f"{memory['peak_allocated_bytes']/mib:.1f} "
                f"reserved baseline/peak={memory['baseline_reserved_bytes']/mib:.1f}/"
                f"{memory['peak_reserved_bytes']/mib:.1f}")
    if report["generation_requested"]:
        generation = report["generation"]
        row = measurements["autonomous_generation"]
        print_result(
            f"  raw generation: termination={generation['termination']} "
            f"steps={generation['decode_steps']} accepted_plates={generation['accepted_plates']} "
            f"wall={row['wall_seconds']:.3f}s"
            + ("" if generation["normal_eos"] else " (failed prefix; not scored)"))
        _print_geometry_resources(row)


def main(argv=None, *, cancelled=None):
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
        elif mode == "infer":
            args["cancelled"] = cancelled
        report = runner(**args)
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("diagnostic", exc)
    if mode == "train":
        _print_training_resources(report)
    elif mode == "infer":
        for row in report["measurements"]:
            if row["name"] == "autonomous_generation":
                _print_geometry_resources(row)
    status = report["status"]
    result_path = output / "performance.json"
    if status != "completed":
        print_result(f"RGFormer diagnostic: {status}; see {result_path}", error=True)
        return 1
    print_result(f"RGFormer diagnostic: completed; see {result_path}")
    return 0


def _command_line():
    from multiprocessing import freeze_support
    freeze_support()
    # Only saved-model inference uses cooperative generation cancellation.
    # Fresh training/learning diagnostics have no resumable publication and
    # retain their normal KeyboardInterrupt semantics during an update.
    if sys.argv[1:2] == ["infer"]:
        return run_with_console_cancellation(main, "diagnostic")
    return main()


if __name__ == "__main__":
    raise SystemExit(_command_line())
