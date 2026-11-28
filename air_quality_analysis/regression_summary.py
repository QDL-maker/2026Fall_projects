# wraps the OLS fit and its HAC uncertainty into one result object

import numpy
import pandas

from air_quality_analysis.hac_covariance import compute_hac_covariance_matrix
from air_quality_analysis.ordinary_least_squares import fit_ordinary_least_squares


class RegressionSummary:
    # holds the numbers we end up reporting:
    #   coefficients / standard_errors / confidence_interval_low / high
    #     -> one value per predictor, indexed by name
    #   observation_count / parameter_count -> plain counts
    #   r_squared -> fit quality of the OLS part
    #   condition_number -> how collinear the design matrix is
    #   maximum_lag -> the HAC lag actually used, after capping

    def __init__(
        self,
        coefficients,
        standard_errors,
        confidence_interval_low,
        confidence_interval_high,
        observation_count,
        parameter_count,
        r_squared,
        condition_number,
        maximum_lag,
    ):
        self.coefficients = coefficients
        self.standard_errors = standard_errors
        self.confidence_interval_low = confidence_interval_low
        self.confidence_interval_high = confidence_interval_high
        self.observation_count = observation_count
        self.parameter_count = parameter_count
        self.r_squared = r_squared
        self.condition_number = condition_number
        self.maximum_lag = maximum_lag


def fit_ols_with_hac_summary(predictors, outcome, maximum_lag):
    # OLS first, then the HAC standard errors on top of it.
    # the confidence intervals use the normal critical value 1.96
    coefficients = fit_ordinary_least_squares(predictors, outcome)
    covariance = compute_hac_covariance_matrix(
        predictors, outcome, coefficients, maximum_lag
    )

    # standard errors are the square roots of the covariance diagonal
    diagonal = numpy.diag(covariance)
    standard_error_values = numpy.sqrt(numpy.clip(diagonal, 0.0, None))
    standard_errors = pandas.Series(
        standard_error_values, index=predictors.columns, name="hac_standard_error"
    )

    critical_value = 1.96
    confidence_interval_low = coefficients - critical_value * standard_errors
    confidence_interval_high = coefficients + critical_value * standard_errors

    # r squared as usual: 1 - rss / tss
    predictor_values = predictors.to_numpy(dtype=float)
    outcome_values = outcome.to_numpy(dtype=float)
    fitted_values = predictor_values.dot(coefficients.to_numpy(dtype=float))
    total_sum_squares = float(numpy.sum((outcome_values - outcome_values.mean()) ** 2))
    residual_sum_squares = float(numpy.sum((outcome_values - fitted_values) ** 2))
    if total_sum_squares == 0.0:
        r_squared = 0.0
    else:
        r_squared = 1.0 - residual_sum_squares / total_sum_squares

    observation_count, parameter_count = predictor_values.shape
    capped_lag = min(maximum_lag, observation_count - 1)

    return RegressionSummary(
        coefficients=coefficients,
        standard_errors=standard_errors,
        confidence_interval_low=confidence_interval_low,
        confidence_interval_high=confidence_interval_high,
        observation_count=observation_count,
        parameter_count=parameter_count,
        r_squared=r_squared,
        condition_number=float(numpy.linalg.cond(predictor_values)),
        maximum_lag=capped_lag,
    )
