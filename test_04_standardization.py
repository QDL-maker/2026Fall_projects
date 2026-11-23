# test 04 - z-score standardization on a real column
# run it with:  python test_04_standardization.py
# standardizes CO(GT) and prints what changed

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.standardization import standardize_series

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

# CO(GT) still has nan values from the -200 codes, those should survive
carbon_monoxide = data_frame["CO(GT)"]
standardized = standardize_series(carbon_monoxide)

print("=== standardizing CO(GT) ===")
print("before: mean =", round(float(carbon_monoxide.mean()), 3),
      " std =", round(float(carbon_monoxide.std(ddof=0)), 3))
print("after:  mean =", round(float(standardized.mean()), 3),
      " std =", round(float(standardized.std(ddof=0)), 3))
print("nan values kept:", int(standardized.isna().sum()))

# peek at a few rows so you can see the rescaling
print()
print("first 5 values, original -> standardized:")
for row_position in range(5):
    original_value = carbon_monoxide.iloc[row_position]
    standardized_value = standardized.iloc[row_position]
    print("   ", original_value, "->", round(float(standardized_value), 3))
