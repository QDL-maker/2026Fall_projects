# tests for the time indicator dummies

import os
import sys
import unittest

import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.time_indicators import build_time_indicators


class TimeIndicatorTests(unittest.TestCase):

    def test_indicator_columns_are_created(self):
        timestamps = pandas.Series(pandas.date_range("2004-03-10", periods=24 * 40, freq="h"))
        result = build_time_indicators(timestamps)
        for expected_column in ["hour_1", "dow_1", "month_4"]:
            self.assertIn(expected_column, result.columns)

    def test_first_level_is_dropped(self):
        timestamps = pandas.Series(pandas.date_range("2004-03-10", periods=24 * 40, freq="h"))
        result = build_time_indicators(timestamps)
        self.assertNotIn("hour_0", result.columns)
        self.assertNotIn("dow_0", result.columns)
        self.assertNotIn("month_3", result.columns)

    def test_indicator_rows_match_input_length(self):
        timestamps = pandas.Series(pandas.date_range("2004-03-10", periods=24 * 40, freq="h"))
        result = build_time_indicators(timestamps)
        self.assertEqual(len(result), 24 * 40)
        self.assertEqual(list(result.index), list(timestamps.index))


if __name__ == "__main__":
    unittest.main()
