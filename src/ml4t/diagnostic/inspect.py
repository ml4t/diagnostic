"""Generate an offline backtest library from explicit run paths."""

from argparse import ArgumentParser
from pathlib import Path

from ml4t.diagnostic.inspection import record_backtest_report
from ml4t.diagnostic.report_delivery import open_report


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("backtest-reports"))
    parser.add_argument("--periods-per-year", type=int)
    parser.add_argument(
        "--open",
        action="store_true",
        help="Request a browser for the output or a previously generated local HTML report.",
    )
    parser.add_argument(
        "--pnl-currency",
        help="Inspect dated net session amounts in this currency (e.g. USD)",
    )
    args = parser.parse_args()
    failed = False
    directory = args.output_dir.expanduser().resolve()
    if not args.runs:
        if not args.open:
            parser.error("Specify a run or use --open for an existing catalog.")
        _open(directory / "index.html")
        return
    if args.open and len(args.runs) == 1 and args.runs[0].suffix == ".html":
        _open(args.runs[0])
        return
    generated = []
    for run in args.runs:
        outcome = record_backtest_report(
            run,
            output_dir=directory,
            periods_per_year=args.periods_per_year,
            pnl_currency=args.pnl_currency,
        )
        if outcome["status"] == "failed":
            print(f"{run} skipped. {outcome['error']}")
            failed = True
            continue
        report = directory / outcome["report"]
        generated.append(report)
        print(report.as_uri())
        for note in outcome["notes"]:
            print(note)
    index = directory / "index.html"
    if index.is_file():
        print(index.as_uri())
    if args.open and generated:
        _open(generated[0] if len(args.runs) == 1 else index)
    if failed:
        raise SystemExit(1)


def _open(path: Path) -> None:
    try:
        requested = open_report(path)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Browser requested for {requested.name}")


if __name__ == "__main__":
    main()
