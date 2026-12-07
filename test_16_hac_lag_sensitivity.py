# test 16 - HAC lag sensitivity on the S1-CO pair
# run it with:  python test_16_hac_lag_sensitivity.py
# refits the interaction model with different lags and shows what moves

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.hac_lag_sensitivity import run_hac_lag_sensitivity

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

result_frame = run_hac_lag_sensitivity(
    data_frame,
    "PT08.S1(CO)",
    "CO(GT)",
    [0, 24, 48, 168],
)

print("=== HAC lag sensitivity, S1-CO ===")
for row_index in range(len(result_frame)):
    lag = int(result_frame.loc[row_index, "hac_lags"])
    beta = float(result_frame.loc[row_index, "interaction_beta"])
    standard_error = float(result_frame.loc[row_index, "interaction_hac_se"])
    p_value = float(result_frame.loc[row_index, "interaction_p_value"])
    print("   lag", lag,
          "-> beta", round(beta, 5),
          " se", round(standard_error, 5),
          " p", round(p_value, 4))

print()
print("the beta column is the same on every row, only the uncertainty moves")
