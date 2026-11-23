# hour, day-of-week and month indicator columns for the regression

import pandas


def build_time_indicators(timestamp_series):
    # turns timestamps into dummy columns: hour_1..hour_23, dow_1..dow_6, month_x
    # the first level of each family is dropped so the intercept stays identified
    # takes a series or a bare datetime index
    if not isinstance(timestamp_series, pandas.Series):
        timestamp_series = pandas.Series(timestamp_series)
    categories = pandas.DataFrame(
        {
            "hour": timestamp_series.dt.hour.astype(str),
            "dow": timestamp_series.dt.dayofweek.astype(str),
            "month": timestamp_series.dt.month.astype(str),
        },
        index=timestamp_series.index,
    )
    indicator_frame = pandas.get_dummies(
        categories,
        prefix=["hour", "dow", "month"],
        drop_first=True,
        dtype=float,
    )
    return indicator_frame
