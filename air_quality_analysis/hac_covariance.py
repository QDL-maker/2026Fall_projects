# newey-west HAC covariance for the OLS coefficients.
# hourly readings are autocorrelated, so the plain standard errors would
# come out too small. this lets residuals correlate up to maximum_lag
# hours back

import numpy


def compute_hac_covariance_matrix(predictors, outcome, coefficients, maximum_lag):
    # the sandwich: bread * meat * bread
    #   bread = (X'X)^-1
    #   meat  = lag-weighted autocovariances of the residuals
    # lag k gets the bartlett weight 1 - k / (max_lag + 1), and the whole
    # matrix gets the small sample factor n / (n - p)
    # asking for a lag past the sample size just caps it at n - 1
    if maximum_lag < 0:
        raise ValueError("maximum_lag must not be negative")

    predictor_values = predictors.to_numpy(dtype=float)
    outcome_values = outcome.to_numpy(dtype=float)
    coefficient_values = coefficients.to_numpy(dtype=float)
    observation_count, parameter_count = predictor_values.shape
    if observation_count <= parameter_count:
        raise ValueError(
            "The model has at least as many parameters as observations"
        )

    # residuals, used to scale every row of X
    residuals = outcome_values - predictor_values.dot(coefficient_values)
    weighted_predictors = predictor_values * residuals[:, None]

    # the lag-0 part is the regular meat matrix
    meat_matrix = weighted_predictors.T.dot(weighted_predictors)

    # lagged autocovariances follow, symmetric around the diagonal
    capped_lag = min(maximum_lag, observation_count - 1)
    for lag in range(1, capped_lag + 1):
        weight = 1.0 - lag / (capped_lag + 1.0)
        lag_covariance = weighted_predictors[lag:].T.dot(weighted_predictors[:-lag])
        meat_matrix = meat_matrix + weight * (lag_covariance + lag_covariance.T)

    cross_product = predictor_values.T.dot(predictor_values)
    bread_inverse = numpy.linalg.pinv(cross_product)
    covariance = bread_inverse.dot(meat_matrix).dot(bread_inverse)
    covariance = covariance * (observation_count / (observation_count - parameter_count))
    return covariance
