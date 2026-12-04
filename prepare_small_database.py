"""Create an independent RGFormer 1–3 pair learning snapshot."""
from __future__ import annotations

from rgformer.cli import PATH_HELP, add_path, make_parser, print_result, report_failure


def build_parser():
    parser = make_parser(__doc__, epilog=PATH_HELP +
                         " Source TXT/JSON files are copied unchanged; the output must be new.")
    add_path(parser, "--output", required=True, help="New snapshot directory (must not exist).")
    parser.add_argument("--pair", action="append", nargs=3, required=True,
                        metavar=("SAMPLE_ID", "SCAN", "REFERENCE"),
                        help="Explicit normalized TXT/reference JSON pair; repeat 1–3 times.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        from rgformer.small_database import prepare_small_database
        result = prepare_small_database(args.output, args.pair)
    except (Exception, KeyboardInterrupt) as exc:
        return report_failure("small database", exc)
    print_result(f"RGFormer: snapshot {result['database_id']}: {result['database']}")
    print_result(f"S={result['sample_count']} "
                 f"thickness_median_normalized={result['thickness_median_normalized']:.12g}")
    for sample in result["samples"]:
        print_result(f"index={sample['sample_index']} id={sample['sample_id']} "
                     f"points={sample['point_count']} N={sample['reference_count']} "
                     f"scan={sample['scan']} reference={sample['model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
