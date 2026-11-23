# tests for the standardization helper

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.standardization import standardize_series


class StandardizationTests(unittest.TestCase):

    def test_standardized_series_has_zero_mean_and_unit_scale(self):
        # after z-scoring the mean is 0 and the std is 1
        series = pandas.Series([1.0, 2.0, 3.0, 4.0], name="value")
        result = standardize_series(series)
        self.assertAlmostEqual(float(result.mean()), 0.0)
        self.assertAlmostEqual(float(result.std(ddof=0)), 1.0)

    def test_constant_series_raises_error(self):
        # nothing to divide by when every value is the same
        series = pandas.Series([2.0, 2.0, 2.0], name="value")
        with self.assertRaises(ValueError):
            standardize_series(series)

    def test_missing_values_are_preserved(self):
        # nan in -> nan out, same length
        series = pandas.Series([1.0, numpy.nan, 3.0], name="value")
        result = standardize_series(series)
        self.assertTrue(bool(numpy.isnan(result.iloc[1])))
        self.assertEqual(len(result), 3)


if __name__ == "__main__":
    unittest.main()
