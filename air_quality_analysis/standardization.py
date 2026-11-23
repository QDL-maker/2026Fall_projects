# z-score helper used all over the analysis

import numpy
import pandas


def standardize_series(series):
    # subtract the mean, divide by the population std (ddof=0)
    # nan values just stay nan, no special handling
    # throws valueerror when there is no scale to divide by:
    #   empty / all-nan input, or a constant column
    non_missing = series.dropna()
    if len(non_missing) == 0:
        raise ValueError("Cannot standardize an empty or all-missing series")

    series_mean = float(series.mean())
    series_standard_deviation = float(series.std(ddof=0))
    if not numpy.isfinite(series_standard_deviation):
        raise ValueError("Cannot standardize a series without a finite scale")
    if series_standard_deviation == 0.0:
        raise ValueError("Cannot standardize a constant series")

    standardized = (series - series_mean) / series_standard_deviation
    return pandas.Series(standardized, index=series.index, name=series.name)
