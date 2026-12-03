# test 11 - the notebook fill on the real data
# run it with:  python test_11_notebook_imputation.py
# fills the sensor columns the way the original notebook did and shows
# how many values were replaced

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

import pandas

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.notebook_style_imputation import (
    apply_notebook_style_imputation,
)

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

# CO(GT) is the column with a fair number of gaps, good for a demo
column_names = ["CO(GT)"]
missing_before = int(data_frame["CO(GT)"].isna().sum())

filled_frame = apply_notebook_style_imputation(data_frame, column_names)
missing_after = int(filled_frame["CO(GT)"].isna().sum())

print("=== notebook-style fill on CO(GT) ===")
print("missing before:", missing_before)
print("missing after :", missing_after)
print("values replaced:", missing_before - missing_after)

# show a few spots that used to be empty
print()
print("first rows that got a filled value:")
shown = 0
for row_index in range(len(data_frame)):
    value_before = data_frame["CO(GT)"].iloc[row_index]
    value_after = filled_frame["CO(GT)"].iloc[row_index]
    if bool(pandas.isna(value_before)) and shown < 5:
        print("   row", row_index, "->", round(float(value_after), 3))
        shown = shown + 1
    if shown >= 5:
        break

# the other columns should be untouched by this call
print()
print("PT08.S1(CO) unchanged:", bool(data_frame["PT08.S1(CO)"].equals(filled_frame["PT08.S1(CO)"])))
