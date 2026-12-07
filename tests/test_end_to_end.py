# runs the whole pipeline against the real dataset.
# skipped when the data file is not around

import json
import os
import sys
import tempfile
import unittest

import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.analysis_runner import run_full_analysis


class EndToEndIntegrationTests(unittest.TestCase):

    def test_full_analysis_on_official_dataset(self):
        data_path = os.environ.get("AIR_QUALITY_DATA")
        if data_path is None:
            data_path = os.path.join(
                REPOSITORY_ROOT, "data", "AirQualityUCI.xlsx"
            )
        if not os.path.isfile(data_path):
            self.skipTest("Official dataset file not available")

        with tempfile.TemporaryDirectory() as directory_path:
            output_directory = os.path.join(directory_path, "output")
            run_full_analysis(
                data_path,
                output_directory,
                repetitions=2,
                seed=597,
                maximum_lag=24,
                gap_lengths=[1, 6],
                masked_fraction=0.05,
            )
            hypothesis_1_path = os.path.join(
                output_directory, "hypothesis_1_humidity_interaction.csv"
            )
            hypothesis_1_frame = pandas.read_csv(hypothesis_1_path)
            manifest_path = os.path.join(
                output_directory, "analysis_manifest.json"
            )
            manifest_file = open(manifest_path, "r", encoding="utf-8")
            try:
                manifest = json.load(manifest_file)
            finally:
                manifest_file.close()

        self.assertEqual(len(hypothesis_1_frame), 3)
        self.assertEqual(manifest["row_count"], 9357)
        self.assertEqual(manifest["seed"], 597)


if __name__ == "__main__":
    unittest.main()
