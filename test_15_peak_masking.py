# test 15 - peak masking experiment on the S1-CO pair
# run it with:  python test_15_peak_masking.py
# hides the sharpest sensor peaks one at a time and shows how much of
# each peak the notebook fill keeps

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.peak_masking_experiment import run_peak_masking_experiment

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

summary, details = run_peak_masking_experiment(
    data_frame,
    "PT08.S1(CO)",
    "CO(GT)",
    peak_count=25,
    minimum_separation_hours=24,
)

print("=== peak masking experiment, S1-CO ===")
print("peaks masked:", summary["masked_peak_count"])
print("median peak excess retention:",
      round(float(summary["median_peak_excess_retention"]), 5))
print("median peak excess attenuation:",
      round(float(summary["median_peak_excess_attenuation"]), 5))
print("mean peak excess attenuation:",
      round(float(summary["mean_peak_excess_attenuation"]), 5))
print("fraction of peaks reduced:", round(float(summary["fraction_of_peaks_reduced"]), 3))

print()
print("first five peaks:")
limit = 5
for row_index in range(len(details)):
    if row_index >= limit:
        break
    timestamp = details.loc[row_index, "timestamp"]
    true_peak = float(details.loc[row_index, "true_peak"])
    filled_peak = float(details.loc[row_index, "imputed_peak"])
    attenuation = float(details.loc[row_index, "peak_excess_attenuation"])
    print("   ", timestamp)
    print("      true", round(true_peak, 3), "-> filled", round(filled_peak, 3),
          " attenuation", round(attenuation, 4))
