"""Run a complete historical hedging experiment in three stages.

Optionally downloads new historical observations from LSEG, consolidates
the stored historical runs into one dataset and runs the walk-forward ML
evaluation. Historical outputs are research estimates, not executable
orders.

Run with --ric, --start, --end and --test-start; see main() for all options.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Scope and the team's own contribution are described in
    detail in DECLARATION_of_AI_Use.pdf.
"""


import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from ml.automatic_dataset import (
    PROJECT_ROOT,
    build_dataset,
)


def run_command(command):
    """Run a command in the project root and stop if it fails.

    Args:
        command: Command and arguments as a list of strings.

    Raises:
        subprocess.CalledProcessError: If the command exits with an error.
    """
    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )


def run_experiment(
    ric,
    start_date,
    end_date,
    test_start,
    cost_tag=None,
    download_start=None,
    download_end=None,
    shares=1000,
    horizons=None,
):
    """Run the download, consolidation and walk-forward evaluation stages.

    Stage 1 (only if a download range is given) calls the historical
    pipeline, stage 2 builds the combined dataset and stage 3 runs the
    walk-forward ML validation.

    Args:
        ric: Reuters Instrument Code of the underlying.
        start_date: First decision date of the dataset.
        end_date: Last decision date of the dataset.
        test_start: First date of the test period (after start_date).
        cost_tag: Transaction-cost tag used to select historical runs.
        download_start: Start of the optional new download (needs download_end).
        download_end: End of the optional new download (needs download_start).
        shares: Number of shares of the hedged position.
        horizons: Hedge horizons in days; defaults to [21, 63, 126].

    Returns:
        tuple[pathlib.Path, pathlib.Path]: The dataset file and the evaluation
        output directory.

    Raises:
        ValueError: If the dates are inconsistent, only one download date is
            given or shares or horizons are not positive.
    """
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    test = pd.Timestamp(test_start).normalize()

    if not start < test <= end:
        raise ValueError(
            "Required: start < test_start <= end."
        )

    if (download_start is None) != (download_end is None):
        raise ValueError(
            "Specify both --download-start and "
            "--download-end, or neither."
        )

    if horizons is None:
        horizons = [21, 63, 126]

    if shares <= 0 or any(h <= 0 for h in horizons):
        raise ValueError(
            "Shares and horizons must be positive."
        )

    print("\n--- EXPERIMENT CONFIGURATION ---", flush=True)
    print(f"Underlying: {ric}", flush=True)
    print(f"Dataset start: {start.date()}", flush=True)
    print(f"Dataset end: {end.date()}", flush=True)
    print(f"Test start: {test.date()}", flush=True)

    # Stage 1: Download new historical observations
    # only if a download range was supplied.
    if download_start is not None:
        dl_start = pd.Timestamp(
            download_start
        ).normalize()

        dl_end = pd.Timestamp(
            download_end
        ).normalize()

        if not start <= dl_start <= dl_end <= end:
            raise ValueError(
                "Download period must be inside "
                "the selected dataset period."
            )

        print(
            "\n--- STAGE 1: HISTORICAL LSEG BACKTEST ---",
            flush=True
        )

        command = [
            sys.executable,
            str(PROJECT_ROOT / "run_historical_pipeline.py"),
            "--ric", ric,
            "--start", str(dl_start.date()),
            "--end", str(dl_end.date()),
            "--shares", str(shares),
            "--horizons",
            *[str(h) for h in horizons],
        ]

        run_command(command)

    # Stage 2: Consolidate compatible historical runs.
    print(
        "\n--- STAGE 2: DATASET CONSOLIDATION ---",
        flush=True
    )

    dataset_path = Path(
        build_dataset(
            ric=ric,
            start_date=start,
            end_date=end,
            cost_tag=cost_tag,
        )
    ).resolve()

    # Stage 3: Perform walk-forward ML evaluation.
    experiment_name = (
        f"{dataset_path.stem}"
        f"_TEST{test:%Y%m%d}"
    )

    output_dir = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "ml_evaluations"
        / experiment_name
    )

    print(
        "\n--- STAGE 3: WALK-FORWARD ML ---",
        flush=True
    )

    command = [
        sys.executable,
        "-m",
        "ml.walk_forward_validation",
        "--dataset",
        str(dataset_path),
        "--test-start",
        str(test.date()),
        "--output-dir",
        str(output_dir),
    ]

    run_command(command)

    print("\n--- EXPERIMENT COMPLETED ---")
    print(f"Dataset: {dataset_path}")
    print(f"Evaluation: {output_dir}")

    return dataset_path, output_dir


def main():
    """Run the module entry point and its workflow.

    Parses the command-line options and runs the experiment.

    Command-line options:
        --ric, --start, --end, --test-start: Required underlying and dates.
        --cost-tag: Optional transaction-cost tag.
        --download-start, --download-end: Optional range of a new download.
        --shares: Number of shares (default 1000).
        --horizons: Hedge horizons in days (default 21 63 126).

    Returns:
        None. The result paths are printed by run_experiment.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run historical hedging data collection, "
            "consolidation and walk-forward ML."
        )
    )

    parser.add_argument(
        "--ric",
        required=True
    )

    parser.add_argument(
        "--start",
        required=True
    )

    parser.add_argument(
        "--end",
        required=True
    )

    parser.add_argument(
        "--test-start",
        required=True
    )

    parser.add_argument(
        "--cost-tag",
        default=None
    )

    parser.add_argument(
        "--download-start",
        default=None
    )

    parser.add_argument(
        "--download-end",
        default=None
    )

    parser.add_argument(
        "--shares",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[21, 63, 126]
    )

    args = parser.parse_args()

    run_experiment(
        ric=args.ric,
        start_date=args.start,
        end_date=args.end,
        test_start=args.test_start,
        cost_tag=args.cost_tag,
        download_start=args.download_start,
        download_end=args.download_end,
        shares=args.shares,
        horizons=args.horizons,
    )


if __name__ == "__main__":
    main()