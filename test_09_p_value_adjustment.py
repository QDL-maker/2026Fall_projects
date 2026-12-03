# test 09 - benjamini-hochberg p-value adjustment
# run it with:  python test_09_p_value_adjustment.py
# takes the raw interaction p-values from the three pairs and adjusts them

import math
import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.interaction_design_matrix import (
    build_interaction_design_matrix,
)
from air_quality_analysis.p_value_adjustment import benjamini_hochberg_adjust
from air_quality_analysis.regression_summary import fit_ols_with_hac_summary

# the three sensor / reference pairs this study looks at
sensor_reference_pairs = [
    ("PT08.S1(CO)", "CO(GT)"),
    ("PT08.S3(NOx)", "NOx(GT)"),
    ("PT08.S4(NO2)", "NO2(GT)"),
]

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

# raw p-values for the three pairs, two-sided normal
raw_p_values = []
pair_names = []
for pair in sensor_reference_pairs:
    predictors, outcome, complete_rows = build_interaction_design_matrix(
        data_frame, pair[0], pair[1]
    )
    summary = fit_ols_with_hac_summary(predictors, outcome, maximum_lag=24)
    term = "reference_by_humidity"
    z_value = float(summary.coefficients[term]) / float(summary.standard_errors[term])
    p_value = math.erfc(abs(z_value) / math.sqrt(2.0))
    raw_p_values.append(p_value)
    pair_names.append(pair[0])

adjusted_p_values = benjamini_hochberg_adjust(raw_p_values)

print("=== benjamini-hochberg correction ===")
for index in range(len(pair_names)):
    print("   ", pair_names[index],
          " raw p =", round(raw_p_values[index], 5),
          " adjusted p =", round(float(adjusted_p_values[index]), 5))

print()
print("adjusted values are never smaller than raw ones:",
      all(float(adjusted_p_values[index]) >= raw_p_values[index] - 1e-12
          for index in range(len(raw_p_values))))

# a tiny made-up example so the correction is visible in one line
print()
print("tiny example: [0.03, 0.001, 0.2] ->",
      list(round(float(value), 4) for value in benjamini_hochberg_adjust([0.03, 0.001, 0.2])))
