# test 08 - regression summary with HAC confidence intervals
# run it with:  python test_08_regression_summary.py
# fits the S1-CO model and prints the fit quality plus the interaction
# estimate with its HAC interval

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.interaction_design_matrix import (
    build_interaction_design_matrix,
)
from air_quality_analysis.regression_summary import fit_ols_with_hac_summary

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

predictors, outcome, complete_rows = build_interaction_design_matrix(
    data_frame, "PT08.S1(CO)", "CO(GT)"
)
summary = fit_ols_with_hac_summary(predictors, outcome, maximum_lag=24)

print("=== regression summary ===")
print("observations:", summary.observation_count)
print("parameters:", summary.parameter_count)
print("r squared:", round(float(summary.r_squared), 4))
print("condition number:", round(float(summary.condition_number), 2))
print("hac lag used:", summary.maximum_lag)

# the interaction term, with its 95 percent interval
term = "reference_by_humidity"
estimate = float(summary.coefficients[term])
low = float(summary.confidence_interval_low[term])
high = float(summary.confidence_interval_high[term])
standard_error = float(summary.standard_errors[term])
print()
print("reference_by_humidity: beta =", round(estimate, 4),
      " se =", round(standard_error, 4))
print("95 percent interval: [", round(low, 4), ",", round(high, 4), "]")
print("interval contains zero:", low <= 0.0 <= high)

# and one control for comparison
control = "temperature_z"
print()
print("temperature_z: beta =", round(float(summary.coefficients[control]), 4),
      " se =", round(float(summary.standard_errors[control]), 4))
