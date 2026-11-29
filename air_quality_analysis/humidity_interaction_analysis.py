# humidity interaction analysis for one sensor/reference pair

import math

from air_quality_analysis.interaction_design_matrix import (
    build_interaction_design_matrix,
)
from air_quality_analysis.regression_summary import fit_ols_with_hac_summary


def analyze_humidity_interaction(data_frame, sensor_column, reference_column, maximum_lag):
    # fits the model and pulls out the reference x humidity term with HAC
    # inference. returns (summary, regression_summary): summary is a plain
    # dict with the interaction beta, its HAC standard error, the two-sided
    # normal p-value, and the reference slope at low / mean / high humidity
    predictors, outcome, complete_rows = build_interaction_design_matrix(
        data_frame, sensor_column, reference_column
    )
    regression_summary = fit_ols_with_hac_summary(
        predictors, outcome, maximum_lag=maximum_lag
    )

    interaction_term = "reference_by_humidity"
    interaction_beta = float(regression_summary.coefficients[interaction_term])
    interaction_standard_error = float(
        regression_summary.standard_errors[interaction_term]
    )
    z_value = interaction_beta / interaction_standard_error
    interaction_p_value = math.erfc(abs(z_value) / math.sqrt(2.0))

    reference_slope = float(regression_summary.coefficients["reference_z"])

    summary = {
        "sensor": sensor_column,
        "reference": reference_column,
        "n_observations": regression_summary.observation_count,
        "r_squared": regression_summary.r_squared,
        "reference_slope_at_mean_humidity": reference_slope,
        "interaction_beta": interaction_beta,
        "interaction_hac_se": interaction_standard_error,
        "interaction_p_value": interaction_p_value,
        "interaction_ci_low": float(
            regression_summary.confidence_interval_low[interaction_term]
        ),
        "interaction_ci_high": float(
            regression_summary.confidence_interval_high[interaction_term]
        ),
        "reference_slope_at_low_humidity_minus_1sd": reference_slope - interaction_beta,
        "reference_slope_at_high_humidity_plus_1sd": reference_slope + interaction_beta,
        "condition_number": regression_summary.condition_number,
        "hac_lags": regression_summary.maximum_lag,
    }
    return summary, regression_summary
