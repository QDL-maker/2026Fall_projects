# tests for the least squares fit

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.ordinary_least_squares import fit_ordinary_least_squares


class OrdinaryLeastSquaresTests(unittest.TestCase):

    def test_exact_fit_on_linear_data(self):
        predictors = pandas.DataFrame(
            {
                "intercept": [1.0, 1.0, 1.0, 1.0],
                "slope": [0.0, 1.0, 2.0, 3.0],
            }
        )
        outcome = pandas.Series([1.0, 3.0, 5.0, 7.0], name="outcome")
        coefficients = fit_ordinary_least_squares(predictors, outcome)
        self.assertAlmostEqual(float(coefficients["intercept"]), 1.0)
        self.assertAlmostEqual(float(coefficients["slope"]), 2.0)

    def test_coefficient_names_match_predictor_columns(self):
        predictors = pandas.DataFrame(
            {
                "intercept": [1.0, 1.0, 1.0, 1.0],
                "first": [1.0, 2.0, 3.0, 4.0],
                "second": [2.0, 1.0, 0.0, -1.0],
            }
        )
        outcome = pandas.Series([3.0, 4.0, 5.0, 6.0], name="outcome")
        coefficients = fit_ordinary_least_squares(predictors, outcome)
        self.assertEqual(list(coefficients.index), ["intercept", "first", "second"])

    def test_too_few_observations_raises_error(self):
        predictors = pandas.DataFrame(
            {
                "intercept": [1.0, 1.0],
                "first": [1.0, 2.0],
                "second": [2.0, 3.0],
            }
        )
        outcome = pandas.Series([1.0, 2.0], name="outcome")
        with self.assertRaises(ValueError):
            fit_ordinary_least_squares(predictors, outcome)


if __name__ == "__main__":
    unittest.main()
