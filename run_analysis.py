# command line front end, run with --help to see the options

import argparse
import os
import sys

REPOSITORY_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.analysis_runner import run_full_analysis


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze humidity modification and imputation distortion "
            "in the UCI air quality data."
        )
    )
    parser.add_argument(
        "--data", required=True, help="Path to AirQualityUCI.xlsx or .csv"
    )
    parser.add_argument(
        "--output",
        default="analysis_results",
        help="Directory for CSV and JSON results",
    )
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=597)
    parser.add_argument("--hac-lags", type=int, default=24)
    parser.add_argument(
        "--gap-lengths",
        type=int,
        nargs="+",
        default=[1, 3, 6, 12, 24],
        help="Artificial outage lengths in hours",
    )
    parser.add_argument(
        "--masked-fraction",
        type=float,
        default=0.05,
        help="Approximate share of rows masked in the gap experiment",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    run_full_analysis(
        arguments.data,
        arguments.output,
        repetitions=arguments.repetitions,
        seed=arguments.seed,
        maximum_lag=arguments.hac_lags,
        gap_lengths=arguments.gap_lengths,
        masked_fraction=arguments.masked_fraction,
    )
    print("Results saved to: {}".format(os.path.abspath(arguments.output)))


if __name__ == "__main__":
    main()
