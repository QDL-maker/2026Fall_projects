# tests for the missingness summary module

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.missingness_summary import summarize_missingness


class MissingnessSummaryTests(unittest.TestCase):

    def test_missing_count_and_percent(self):
        # 2 of 5 values missing -> 40 percent
        data_frame = pandas.DataFrame(
            {"value": [1.0, numpy.nan, 3.0, numpy.nan, 5.0]}
        )
        result = summarize_missingness(data_frame, ["value"])
        self.assertEqual(result.loc[0, "variable"], "value")
        self.assertEqual(result.loc[0, "missing_count"], 2)
        self.assertAlmostEqual(result.loc[0, "missing_percent"], 40.0)

    def test_longest_missing_run_rows(self):
        # pattern [value, nan, nan, value, nan] -> longest run is 2
        data_frame = pandas.DataFrame(
            {"value": [1.0, numpy.nan, numpy.nan, 2.0, numpy.nan]}
        )
        result = summarize_missingness(data_frame, ["value"])
        self.assertEqual(result.loc[0, "longest_missing_run_rows"], 2)

    def test_missing_column_raises_error(self):
        # asking for a column that is not there should blow up
        data_frame = pandas.DataFrame({"value": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            summarize_missingness(data_frame, ["absent_column"])


if __name__ == "__main__":
    unittest.main()
