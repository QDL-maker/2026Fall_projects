# tests for the analysis runner

import json
import os
import sys
import tempfile
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.analysis_runner import run_full_analysis

EXPECTED_FILE_NAMES = [
    "hypothesis_1_humidity_interaction.csv",
    "hypothesis_2_imputation_summary.csv",
    "hypothesis_2_peak_summary.csv",
    "imputation_simulation_details.csv",
    "peak_masking_details.csv",
    "hypothesis_2_gap_length_summary.csv",
    "gap_length_simulation_details.csv",
    "hypothesis_1_hac_sensitivity.csv",
    "data_quality_summary.csv",
    "analysis_manifest.json",
]


def _format_number(value):
    return "{:.4f}".format(value).replace(".", ",")


def _write_synthetic_dataset(file_path, row_count):
    random_generator = numpy.random.default_rng(71)
    header = (
        "Date;Time;PT08.S1(CO);PT08.S3(NOx);PT08.S4(NO2);"
        "CO(GT);NOx(GT);NO2(GT);T;RH;AH"
    )
    lines = [header]
    start = pandas.Timestamp("2004-01-01 00:00")
    for row_index in range(row_count):
        timestamp = start + pandas.Timedelta(hours=row_index)
        reference_co = 2.0 + float(random_generator.normal(0.0, 0.5))
        reference_nox = 200.0 + float(random_generator.normal(0.0, 40.0))
        reference_no2 = 100.0 + float(random_generator.normal(0.0, 20.0))
        humidity = 50.0 + float(random_generator.normal(0.0, 10.0))
        temperature = 15.0 + float(random_generator.normal(0.0, 5.0))
        absolute_humidity = 0.8 * humidity + float(random_generator.normal(0.0, 1.0))
        sensor_co = 100.0 + 20.0 * reference_co + float(random_generator.normal(0.0, 5.0))
        sensor_nox = 300.0 - 20.0 * reference_nox + float(random_generator.normal(0.0, 5.0))
        sensor_no2 = 150.0 + 5.0 * reference_no2 + float(random_generator.normal(0.0, 5.0))
        date_text = timestamp.strftime("%d/%m/%Y")
        time_text = timestamp.strftime("%H.%M.%S")
        row_text = "{};{};{};{};{};{};{};{};{};{};{}".format(
            date_text,
            time_text,
            _format_number(sensor_co),
            _format_number(sensor_nox),
            _format_number(sensor_no2),
            _format_number(reference_co),
            _format_number(reference_nox),
            _format_number(reference_no2),
            _format_number(temperature),
            _format_number(humidity),
            _format_number(absolute_humidity),
        )
        lines.append(row_text)
    output_file = open(file_path, "w", encoding="utf-8")
    try:
        output_file.write("\n".join(lines))
    finally:
        output_file.close()


class AnalysisRunnerTests(unittest.TestCase):

    def test_run_full_analysis_writes_all_expected_files(self):
        with tempfile.TemporaryDirectory() as directory_path:
            data_path = os.path.join(directory_path, "AirQualityUCI.csv")
            output_directory = os.path.join(directory_path, "output")
            _write_synthetic_dataset(data_path, 240)
            written = run_full_analysis(
                data_path,
                output_directory,
                repetitions=2,
                seed=597,
                maximum_lag=24,
                gap_lengths=[1, 3],
                masked_fraction=0.05,
            )
            for file_name in EXPECTED_FILE_NAMES:
                self.assertIn(file_name, written)
                self.assertTrue(
                    os.path.isfile(os.path.join(output_directory, file_name))
                )

    def test_manifest_records_settings(self):
        with tempfile.TemporaryDirectory() as directory_path:
            data_path = os.path.join(directory_path, "AirQualityUCI.csv")
            output_directory = os.path.join(directory_path, "output")
            _write_synthetic_dataset(data_path, 240)
            run_full_analysis(
                data_path,
                output_directory,
                repetitions=2,
                seed=597,
                maximum_lag=24,
                gap_lengths=[1, 3],
                masked_fraction=0.05,
            )
            manifest_path = os.path.join(
                output_directory, "analysis_manifest.json"
            )
            manifest_file = open(manifest_path, "r", encoding="utf-8")
            try:
                manifest = json.load(manifest_file)
            finally:
                manifest_file.close()
        self.assertEqual(manifest["seed"], 597)
        self.assertEqual(manifest["repetitions"], 2)
        self.assertEqual(manifest["hac_lags"], 24)
        self.assertEqual(manifest["row_count"], 240)
        self.assertEqual(manifest["controlled_gap_lengths_hours"], [1, 3])
        self.assertEqual(manifest["primary_humidity_variable"], "RH")
        self.assertEqual(
            manifest["notebook_imputation_order"],
            ["date-level column mean", "chronological forward fill"],
        )


if __name__ == "__main__":
    unittest.main()
