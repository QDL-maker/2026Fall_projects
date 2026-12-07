# how much does the humidity interaction care about the HAC lag choice?
# the coefficient itself never moves because the fit does not change,
# only its standard error and p-value react to the lag

import pandas

from air_quality_analysis.humidity_interaction_analysis import (
    analyze_humidity_interaction,
)


def run_hac_lag_sensitivity(data_frame, sensor_column, reference_column, lag_list):
    # one row per lag, for a single sensor/reference pair: hac_lags,
    # interaction_beta, interaction_hac_se, interaction_p_value.
    # the BH correction across pairs happens later, in the runner
    rows = []
    for lag_value in lag_list:
        maximum_lag = int(lag_value)
        summary, regression_summary = analyze_humidity_interaction(
            data_frame, sensor_column, reference_column, maximum_lag=maximum_lag
        )
        rows.append(
            {
                "hac_lags": maximum_lag,
                "interaction_beta": float(summary["interaction_beta"]),
                "interaction_hac_se": float(summary["interaction_hac_se"]),
                "interaction_p_value": float(summary["interaction_p_value"]),
            }
        )
    return pandas.DataFrame(rows)
