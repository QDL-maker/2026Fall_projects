# least squares fit via numpy.linalg.lstsq

import numpy
import pandas


def fit_ordinary_least_squares(predictors, outcome):
    # fits y = X b and returns the coefficients as a series
    # indexed by the predictor column names
    # throws when there are at least as many parameters as rows
    predictor_values = predictors.to_numpy(dtype=float)
    outcome_values = outcome.to_numpy(dtype=float)
    observation_count, parameter_count = predictor_values.shape
    if observation_count <= parameter_count:
        raise ValueError(
            "The model has at least as many parameters as observations"
        )

    solution, residuals, rank, singular_values = numpy.linalg.lstsq(
        predictor_values, outcome_values, rcond=None
    )
    coefficients = pandas.Series(solution, index=predictors.columns, name="coefficient")
    return coefficients
