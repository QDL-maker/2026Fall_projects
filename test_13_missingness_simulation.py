# test 13 - missingness simulation experiment on the S1-CO pair
# run it with:  python test_13_missingness_simulation.py
# punches artificial gaps into known-complete rows and compares the
# interaction coefficient with the clean baseline

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.missingness_simulation_experiment import (
    run_missingness_simulation_experiment,
)

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

summary, details = run_missingness_simulation_experiment(
    data_frame,
    "PT08.S1(CO)",
    "CO(GT)",
    repetitions=5,
    seed=597,
)

print("=== missingness simulation, S1-CO ===")
print("repetitions:", summary["repetitions"])
print("baseline interaction beta:", round(float(summary["baseline_interaction_beta"]), 4))
print("mean imputed beta        :", round(float(summary["mean_imputed_interaction_beta"]), 4))
print("mean bias                :", round(float(summary["mean_interaction_bias"]), 4))
print("mean absolute bias       :", round(float(summary["mean_absolute_interaction_bias"]), 4))
print("bias 2.5 to 97.5 percent :",
      round(float(summary["interaction_bias_q025"]), 4),
      "to",
      round(float(summary["interaction_bias_q975"]), 4))

print()
print("sensor masked RMSE (mean):", round(float(summary["mean_sensor_masked_rmse"]), 2))
print("reference masked RMSE    :", round(float(summary["mean_reference_masked_rmse"]), 2))
print("sensor sd ratio          :", round(float(summary["mean_sensor_sd_ratio"]), 4))

print()
print("imputed beta per repetition:")
for row_index in range(len(details)):
    repetition = int(details.loc[row_index, "repetition"])
    beta = float(details.loc[row_index, "imputed_interaction_beta"])
    print("   repetition", repetition, "->", round(beta, 4))
