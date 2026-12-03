# the missing-value handling of the original kaggle notebook, reproduced
# so its effect can be measured. gaps get the mean of their date, then
# whatever is left gets the previous observation. this is not a good way
# to fill data, that is the whole point of testing it

import pandas


def apply_notebook_style_imputation(data_frame, column_names):
    # needs a timestamp column and works in chronological order.
    # only the listed columns get filled, everything else is left alone.
    # returns a copy, the input frame is not touched
    result = data_frame.sort_values("timestamp").copy()
    date_key = result["timestamp"].dt.normalize()
    for column_name in column_names:
        date_means = result.groupby(date_key, sort=False)[column_name].transform("mean")
        result[column_name] = result[column_name].fillna(date_means)
        result[column_name] = result[column_name].ffill()
    return result
