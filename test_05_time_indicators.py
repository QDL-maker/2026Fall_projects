# test 05 - time indicator dummies on the real data
# run it with:  python test_05_time_indicators.py
# builds the hour / weekday / month dummy columns and shows what comes out

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.time_indicators import build_time_indicators

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

indicators = build_time_indicators(data_frame["timestamp"])

print("=== time indicators ===")
print("rows:", len(indicators))
print("dummy columns created:", len(indicators.columns))

# the families are hour_0..23, dow_0..6 and month_x minus one level each
hour_columns = []
dow_columns = []
month_columns = []
for column_name in indicators.columns:
    if column_name.startswith("hour_"):
        hour_columns.append(column_name)
    elif column_name.startswith("dow_"):
        dow_columns.append(column_name)
    else:
        month_columns.append(column_name)
print("hour columns:", len(hour_columns), " dow columns:", len(dow_columns),
      " month columns:", len(month_columns))

# look at two rows and show which hour dummy is active in each
print()
for row_index in [0, 6]:
    active_hour = "none (dropped level)"
    for column_name in hour_columns:
        if float(indicators.loc[row_index, column_name]) == 1.0:
            active_hour = column_name
    print("row", row_index, "-> active hour dummy:", active_hour)

# sanity: each row of hour dummies sums to 0 or 1 (1 when hour is not the dropped one)
print()
first_hour_row = indicators.iloc[0]
hour_sum = 0.0
for column_name in hour_columns:
    hour_sum = hour_sum + float(first_hour_row[column_name])
print("hour dummy sum of first row:", hour_sum, "(dropped level gives 0, others 1)")
