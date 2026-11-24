# tests for the HAC covariance, checked against a manual loop
# implementation of the same formula

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.hac_covariance import compute_hac_covariance_matrix
from air_quality_analysis.ordinary_least_squares import fit_ordinary_least_squares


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


def _manual_hac_covariance(predictors, outcome, coefficients, maximum_lag):
    predictor_values = predictors.to_numpy(dtype=float)
    outcome_values = outcome.to_numpy(dtype=float)
    coefficient_values = coefficients.to_numpy(dtype=float)
    observation_count, parameter_count = predictor_values.shape

    residuals = numpy.zeros(observation_count, dtype=float)
    for row_index in range(observation_count):
        fitted_value = 0.0
        for parameter_index in range(parameter_count):
            fitted_value = (
                fitted_value
                + predictor_values[row_index, parameter_index]
                * coefficient_values[parameter_index]
            )
        residuals[row_index] = outcome_values[row_index] - fitted_value

    bread_matrix = numpy.zeros((parameter_count, parameter_count), dtype=float)
    for first_index in range(parameter_count):
        for second_index in range(parameter_count):
            total = 0.0
            for row_index in range(observation_count):
                total = (
                    total
                    + predictor_values[row_index, first_index]
                    * predictor_values[row_index, second_index]
                )
            bread_matrix[first_index, second_index] = total
    bread_inverse = numpy.linalg.inv(bread_matrix)

    meat_matrix = numpy.zeros((parameter_count, parameter_count), dtype=float)
    for lag in range(0, maximum_lag + 1):
        if lag == 0:
            weight = 1.0
        else:
            weight = 1.0 - lag / (maximum_lag + 1.0)
        for first_index in range(parameter_count):
            for second_index in range(parameter_count):
                total = 0.0
                for row_index in range(lag, observation_count):
                    total = (
                        total
                        + residuals[row_index]
                        * predictor_values[row_index, first_index]
                        * residuals[row_index - lag]
                        * predictor_values[row_index - lag, second_index]
                    )
                if lag == 0:
                    meat_matrix[first_index, second_index] = (
                        meat_matrix[first_index, second_index] + weight * total
                    )
                else:
                    meat_matrix[first_index, second_index] = (
                        meat_matrix[first_index, second_index] + weight * total
                    )
                    meat_matrix[second_index, first_index] = (
                        meat_matrix[second_index, first_index] + weight * total
                    )

    correction = observation_count / (observation_count - parameter_count)
    covariance = bread_inverse.dot(meat_matrix).dot(bread_inverse) * correction
    return covariance


class HacCovarianceTests(unittest.TestCase):

    def test_hac_covariance_matches_manual_computation(self):
        predictors, outcome = _build_toy_problem()
        coefficients = fit_ordinary_least_squares(predictors, outcome)
        actual = compute_hac_covariance_matrix(
            predictors, outcome, coefficients, maximum_lag=3
        )
        expected = _manual_hac_covariance(predictors, outcome, coefficients, 3)
        numpy.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)

    def test_zero_lag_equals_homoskedastic_formula(self):
        predictors, outcome = _build_toy_problem()
        coefficients = fit_ordinary_least_squares(predictors, outcome)
        actual = compute_hac_covariance_matrix(
            predictors, outcome, coefficients, maximum_lag=0
        )
        expected = _manual_hac_covariance(predictors, outcome, coefficients, 0)
        numpy.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)

    def test_maximum_lag_is_capped_by_sample_size(self):
        predictors, outcome = _build_toy_problem()
        coefficients = fit_ordinary_least_squares(predictors, outcome)
        oversized = compute_hac_covariance_matrix(
            predictors, outcome, coefficients, maximum_lag=500
        )
        capped = compute_hac_covariance_matrix(
            predictors, outcome, coefficients, maximum_lag=7
        )
        numpy.testing.assert_allclose(oversized, capped, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
