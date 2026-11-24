# test 07 - least squares fit and HAC standard errors
# run it with:  python test_07_least_squares_hac.py
# fits the S1-CO interaction model and shows the coefficients,
# then how the HAC standard errors grow with the lag

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.hac_covariance import compute_hac_covariance_matrix
from air_quality_analysis.interaction_design_matrix import (
    build_interaction_design_matrix,
)
from air_quality_analysis.ordinary_least_squares import fit_ordinary_least_squares

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

predictors, outcome, complete_rows = build_interaction_design_matrix(
    data_frame, "PT08.S1(CO)", "CO(GT)"
)
coefficients = fit_ordinary_least_squares(predictors, outcome)

print("=== least squares coefficients (first 8) ===")
for column_name in list(predictors.columns[0:8]):
    print("   ", column_name, "->", round(float(coefficients[column_name]), 4))

# the reference slope at mean humidity is the one worth watching
print()
print("reference slope at mean humidity:", round(float(coefficients["reference_z"]), 4))

# HAC standard errors change with the lag, the coefficients do not
print()
print("=== HAC standard error of reference_by_humidity by lag ===")
for lag in [0, 24, 168]:
    covariance = compute_hac_covariance_matrix(predictors, outcome, coefficients, lag)
    names = list(predictors.columns)
    position = names.index("reference_by_humidity")
    standard_error = float(covariance[position, position]) ** 0.5
    print("   lag", lag, "-> se =", round(standard_error, 5))
