# design matrix for the humidity interaction model.
# the question is whether humidity changes how the sensor tracks the
# reference, so the model gets a reference x humidity term plus controls

import pandas

import air_quality_analysis.constants as constants
from air_quality_analysis.standardization import standardize_series
from air_quality_analysis.time_indicators import build_time_indicators


def build_interaction_design_matrix(data_frame, sensor_column, reference_column):
    # builds predictors and the outcome from the complete-case rows of the
    # input. returns (predictors, outcome, complete_rows) where predictors
    # holds, in order: intercept, reference_z, reference_z_squared,
    # humidity_z, temperature_z, temperature_z_squared,
    # reference_by_humidity, elapsed_days_z, then the hour/dow/month dummies.
    # the squared terms are there so ordinary curvature in the response
    # does not get blamed on humidity
    needed_columns = ["timestamp", sensor_column, reference_column, "T", "RH"]
    for column_name in needed_columns:
        if column_name not in data_frame.columns:
            raise ValueError("Column not found in data frame: {}".format(column_name))

    complete_rows = data_frame.loc[:, needed_columns].dropna()
    complete_rows = complete_rows.sort_values("timestamp")
    complete_rows = complete_rows.reset_index(drop=True)
    if len(complete_rows) < 2:
        raise ValueError("Too few complete rows to build a design matrix")

    # z-scores for the continuous columns
    reference_z = standardize_series(complete_rows[reference_column])
    humidity_z = standardize_series(complete_rows["RH"])
    temperature_z = standardize_series(complete_rows["T"])

    # long-term drift, measured in days since the first timestamp
    start_timestamp = complete_rows["timestamp"].min()
    elapsed_seconds = (complete_rows["timestamp"] - start_timestamp).dt.total_seconds()
    elapsed_days_z = standardize_series(elapsed_seconds / 86400.0)

    outcome = standardize_series(complete_rows[sensor_column])

    predictors = pandas.DataFrame(index=complete_rows.index)
    predictors["intercept"] = 1.0
    predictors["reference_z"] = reference_z
    predictors["reference_z_squared"] = reference_z * reference_z
    predictors["humidity_z"] = humidity_z
    predictors["temperature_z"] = temperature_z
    predictors["temperature_z_squared"] = temperature_z * temperature_z
    predictors["reference_by_humidity"] = reference_z * humidity_z  # the term under test
    predictors["elapsed_days_z"] = elapsed_days_z

    # calendar dummies so hour-of-day and seasonal patterns stay out of the way
    time_indicators = build_time_indicators(complete_rows["timestamp"])
    for indicator_column in time_indicators.columns:
        predictors[indicator_column] = time_indicators[indicator_column]

    predictors = predictors.astype(float)
    return predictors, outcome, complete_rows
