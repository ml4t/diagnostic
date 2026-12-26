"""Generate an offline backtest library from explicit run paths."""

from argparse import ArgumentParser
from pathlib import Path

from ml4t.diagnostic import inspect_backtest


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("backtest-reports"))
    parser.add_argument("--periods-per-year", type=int)
    parser.add_argument(
        "--pnl-currency", help="Inspect dated net session amounts in this currency (e.g. USD)"
    )
    args = parser.parse_args()
    failed = False
    for run in args.runs:
        try:
            report = inspect_backtest(
                run,
                output_dir=args.output_dir,
                periods_per_year=args.periods_per_year,
                pnl_currency=args.pnl_currency,
            )
        except (OSError, ValueError) as exc:
            print(f"{run} skipped. {exc}")
            failed = True
        else:
            print(report.as_uri())
    index = args.output_dir.resolve() / "index.html"
    if index.exists():
        print(index.as_uri())
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
