# test 06 - the humidity interaction design matrix on real data
# run it with:  python test_06_interaction_design_matrix.py
# builds the model matrix and shows its shape and columns

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.interaction_design_matrix import (
    build_interaction_design_matrix,
)

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

# the S1-CO pair is the primary one, use it here
predictors, outcome, complete_rows = build_interaction_design_matrix(
    data_frame, "PT08.S1(CO)", "CO(GT)"
)

print("=== interaction design matrix ===")
print("rows kept (complete cases):", len(complete_rows))
print("rows dropped (missing values):", len(data_frame) - len(complete_rows))
print("predictor columns:", len(predictors.columns))

# show the hand-built columns before the calendar dummies
print()
print("first 8 predictor columns:", list(predictors.columns[0:8]))
print("calendar dummy columns:", len(predictors.columns) - 8)

# the interaction term is the one the whole analysis is about
interaction = predictors["reference_by_humidity"]
print()
print("reference_by_humidity: mean =", round(float(interaction.mean()), 4),
      " std =", round(float(interaction.std(ddof=0)), 4))

# outcome should be standardized too
print("outcome mean =", round(float(outcome.mean()), 4),
      " std =", round(float(outcome.std(ddof=0)), 4))
