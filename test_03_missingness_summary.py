# test 03 - missingness summary on the real data
# run it with:  python test_03_missingness_summary.py
# prints how much data is missing per column and the longest missing streak

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.missingness_summary import summarize_missingness

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

# check every measurement column
columns_to_check = []
for column_name in data_frame.columns:
    if column_name != "Date" and column_name != "Time" and column_name != "timestamp":
        columns_to_check.append(column_name)

summary = summarize_missingness(data_frame, columns_to_check)

print("=== missingness summary ===")
for row_position in range(len(summary)):
    variable = summary.loc[row_position, "variable"]
    missing_count = summary.loc[row_position, "missing_count"]
    missing_percent = summary.loc[row_position, "missing_percent"]
    longest_run = summary.loc[row_position, "longest_missing_run_rows"]
    print("   ", variable, "->", missing_count, "missing (", round(missing_percent, 1), "% )",
          " longest streak:", longest_run)

# NMHC(GT) is the worst one, the paper says its sensor was unreliable
print()
print("note: NMHC(GT) is mostly -200, that column is basically unusable")
