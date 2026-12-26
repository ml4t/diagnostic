"""Generate an offline backtest library from explicit run paths."""

import json
from argparse import ArgumentParser
from pathlib import Path

import polars as pl

from ml4t.diagnostic import inspect_backtest
from ml4t.diagnostic.inspection import _file_identity
from ml4t.diagnostic.visualization.backtest.library import _run_id, _save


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
    directory = args.output_dir.expanduser().resolve()
    for run in args.runs:
        run_id = _run_id(_file_identity(run.expanduser(), args.pnl_currency, None))
        try:
            report = inspect_backtest(
                run,
                output_dir=args.output_dir,
                periods_per_year=args.periods_per_year,
                pnl_currency=args.pnl_currency,
            )
            record = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError, ImportError, pl.exceptions.PolarsError) as exc:
            outcome = {"status": "failed", "report": None, "error": str(exc)}
            print(f"{run} skipped. {exc}")
            failed = True
        else:
            outcome = {"status": record["status"], "report": report.name, "notes": record["notes"]}
            print(report.as_uri())
            for note in record["notes"]:
                print(note)
        try:
            outcomes = directory / "outcomes"
            outcomes.mkdir(exist_ok=True, parents=True)
            _save(outcomes / (run_id + ".json"), json.dumps({"run_id": run_id, **outcome}))
        except OSError as exc:
            print(f"Cannot record outcome for {run}. {exc}")
            failed = True
    index = directory / "index.html"
    if index.is_file():
        print(index.as_uri())
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
