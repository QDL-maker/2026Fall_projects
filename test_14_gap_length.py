# test 14 - gap length experiment on the S1-CO pair
# run it with:  python test_14_gap_length.py
# cuts blocks of 1, 6 and 24 hours out of known-complete rows and shows
# how the fill affects the interaction coefficient and the short term noise

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.gap_length_experiment import run_gap_length_experiment

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

summary_frame, details_frame = run_gap_length_experiment(
    data_frame,
    "PT08.S1(CO)",
    "CO(GT)",
    gap_lengths=[1, 6, 24],
    repetitions=3,
    masked_fraction=0.05,
    seed=17,
)

print("=== gap length experiment, S1-CO ===")
print("detail rows:", len(details_frame))
print()
for row_index in range(len(summary_frame)):
    gap_length = int(summary_frame.loc[row_index, "gap_length_hours"])
    absolute_bias = float(summary_frame.loc[row_index, "mean_absolute_interaction_bias"])
    difference_ratio = float(
        summary_frame.loc[row_index, "mean_first_difference_sd_ratio"]
    )
    masked_rmse = float(summary_frame.loc[row_index, "mean_sensor_masked_rmse"])
    print("gap", gap_length, "hours ->")
    print("   mean absolute bias:", round(absolute_bias, 5))
    print("   first difference sd ratio:", round(difference_ratio, 4))
    print("   sensor masked rmse:", round(masked_rmse, 2))
