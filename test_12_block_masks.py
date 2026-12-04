# test 12 - block mask sampling on the real missingness pattern
# run it with:  python test_12_block_masks.py
# rolls the real gaps to new positions and samples blocks of 24 hours

import os
import sys

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

import numpy

from air_quality_analysis.block_mask_sampling import (
    find_consecutive_hour_starts,
    roll_missing_mask,
    sample_non_overlapping_blocks,
)
from air_quality_analysis.data_loading import load_air_quality

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
data_frame = load_air_quality(csv_path)

random_generator = numpy.random.default_rng(7)

# the real gap pattern of CO(GT), rolled to a new position
source_mask = data_frame["CO(GT)"].isna().to_numpy()
rolled_mask = roll_missing_mask(source_mask, len(data_frame), random_generator)

print("=== rolled missingness mask ===")
print("real missing points in the source pattern:", int(source_mask.sum()))
print("missing points after rolling:", int(rolled_mask.sum()))
print("mask length:", len(rolled_mask))

# where can a full 24 hour block start, given the calendar gaps
starts = find_consecutive_hour_starts(data_frame["timestamp"], 24)
print()
print("=== 24 hour blocks ===")
print("possible block starts:", len(starts))

# sample blocks until about 120 points are masked
mask = sample_non_overlapping_blocks(starts, 24, 120, random_generator)
print("sampled mask length:", len(mask))
print("masked points:", int(mask.sum()))
print("whole blocks taken:", int(mask.sum()) // 24)

# show the first few selected block starts
print()
print("first five selected starts:")
shown = 0
position = 0
while position < len(mask) and shown < 5:
    if bool(mask[position]):
        print("   row", position, "->", data_frame["timestamp"].iloc[position])
        position = position + 24
        shown = shown + 1
    else:
        position = position + 1
