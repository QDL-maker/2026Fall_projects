# tests for the result output writer

import json
import os
import sys
import tempfile
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.result_output import write_manifest, write_result_tables


class ResultOutputTests(unittest.TestCase):

    def test_csv_files_are_written(self):
        table = pandas.DataFrame({"alpha": [1.0, 2.0], "beta": [3.0, 4.0]})
        with tempfile.TemporaryDirectory() as directory_path:
            written = write_result_tables(
                directory_path, {"first_table.csv": table}
            )
            self.assertIn("first_table.csv", written)
            loaded = pandas.read_csv(os.path.join(directory_path, "first_table.csv"))
        self.assertEqual(len(loaded), 2)
        self.assertAlmostEqual(float(loaded.loc[0, "alpha"]), 1.0)

    def test_missing_directory_is_created(self):
        table = pandas.DataFrame({"value": [1.0]})
        with tempfile.TemporaryDirectory() as directory_path:
            nested_path = os.path.join(directory_path, "deep", "output")
            write_result_tables(nested_path, {"table.csv": table})
            self.assertTrue(os.path.isdir(nested_path))
            self.assertTrue(os.path.isfile(os.path.join(nested_path, "table.csv")))

    def test_manifest_json_is_valid(self):
        manifest = {"seed": 597, "repetitions": 100, "pairs": {"a": "b"}}
        with tempfile.TemporaryDirectory() as directory_path:
            write_manifest(directory_path, manifest)
            manifest_path = os.path.join(directory_path, "analysis_manifest.json")
            with open(manifest_path, "r", encoding="utf-8") as manifest_file:
                loaded = json.load(manifest_file)
        self.assertEqual(loaded["seed"], 597)
        self.assertEqual(loaded["repetitions"], 100)


if __name__ == "__main__":
    unittest.main()
