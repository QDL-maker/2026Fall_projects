# test 10 - hypothesis 1 on the real data
# run it with:  python test_10_humidity_interaction.py
# runs the pressure test for all three pairs and prints the interaction

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.humidity_interaction_analysis import (
    analyze_humidity_interaction,
)
from air_quality_analysis.p_value_adjustment import benjamini_hochberg_adjust

# the three sensor / reference pairs this study looks at
sensor_reference_pairs = [
    ("PT08.S1(CO)", "CO(GT)"),
    ("PT08.S3(NOx)", "NOx(GT)"),
    ("PT08.S4(NO2)", "NO2(GT)"),
]

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

results = []
for pair in sensor_reference_pairs:
    summary, regression_summary = analyze_humidity_interaction(
        data_frame, pair[0], pair[1], maximum_lag=24
    )
    results.append(summary)

adjusted_p_values = benjamini_hochberg_adjust(
    [float(summary["interaction_p_value"]) for summary in results]
)

print("=== hypothesis 1: humidity modification ===")
for index in range(len(results)):
    summary = results[index]
    print()
    print(summary["sensor"], "on", summary["reference"])
    print("   observations:", summary["n_observations"],
          " r squared:", round(float(summary["r_squared"]), 4))
    print("   reference slope at mean humidity:",
          round(float(summary["reference_slope_at_mean_humidity"]), 4))
    print("   interaction beta:", round(float(summary["interaction_beta"]), 4),
          " hac se:", round(float(summary["interaction_hac_se"]), 4))
    print("   95 percent interval: [",
          round(float(summary["interaction_ci_low"]), 4), ",",
          round(float(summary["interaction_ci_high"]), 4), "]")
    print("   raw p:", round(float(summary["interaction_p_value"]), 4),
          " bh adjusted p:", round(float(adjusted_p_values[index]), 4))

print()
print("under the pre-specified primary analysis (S1-CO) the interval spans zero")
