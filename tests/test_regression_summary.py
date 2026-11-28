# tests for the regression summary

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.hac_covariance import compute_hac_covariance_matrix
from air_quality_analysis.ordinary_least_squares import fit_ordinary_least_squares
from air_quality_analysis.regression_summary import fit_ols_with_hac_summary


def _build_toy_problem():
    predictors = pandas.DataFrame(
        {
            "intercept": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "slope": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        }
    )
    outcome = pandas.Series(
        [1.1, 2.2, 2.8, 4.1, 5.2, 5.9, 7.0, 8.3], name="outcome"
    )
    return predictors, outcome


class RegressionSummaryTests(unittest.TestCase):

    def test_standard_errors_are_square_roots_of_diagonal(self):
        predictors, outcome = _build_toy_problem()
        result = fit_ols_with_hac_summary(predictors, outcome, maximum_lag=2)
        coefficients = fit_ordinary_least_squares(predictors, outcome)
        covariance = compute_hac_covariance_matrix(
            predictors, outcome, coefficients, maximum_lag=2
        )
        for index, name in enumerate(predictors.columns):
            expected = float(numpy.sqrt(covariance[index, index]))
            self.assertAlmostEqual(float(result.standard_errors[name]), expected)

    def test_confidence_interval_uses_1_96(self):
        predictors, outcome = _build_toy_problem()
        result = fit_ols_with_hac_summary(predictors, outcome, maximum_lag=2)
        for name in predictors.columns:
            center = float(result.coefficients[name])
            half_width = 1.96 * float(result.standard_errors[name])
            self.assertAlmostEqual(
                float(result.confidence_interval_low[name]), center - half_width
            )
            self.assertAlmostEqual(
                float(result.confidence_interval_high[name]), center + half_width
            )

    def test_r_squared_matches_manual_computation(self):
        predictors, outcome = _build_toy_problem()
        result = fit_ols_with_hac_summary(predictors, outcome, maximum_lag=0)
        coefficients = fit_ordinary_least_squares(predictors, outcome)
        fitted = predictors.to_numpy(dtype=float).dot(coefficients.to_numpy(dtype=float))
        observed = outcome.to_numpy(dtype=float)
        total_sum_squares = float(numpy.sum((observed - observed.mean()) ** 2))
        residual_sum_squares = float(numpy.sum((observed - fitted) ** 2))
        expected = 1.0 - residual_sum_squares / total_sum_squares
        self.assertAlmostEqual(float(result.r_squared), expected)

    def test_summary_records_counts_and_lag(self):
        predictors, outcome = _build_toy_problem()
        result = fit_ols_with_hac_summary(predictors, outcome, maximum_lag=2)
        self.assertEqual(result.observation_count, 8)
        self.assertEqual(result.parameter_count, 2)
        self.assertEqual(result.maximum_lag, 2)


if __name__ == "__main__":
    unittest.main()
