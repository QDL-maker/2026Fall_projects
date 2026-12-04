# tests for the mask sampling helpers

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.block_mask_sampling import (
    find_consecutive_hour_starts,
    roll_missing_mask,
    sample_non_overlapping_blocks,
)


class BlockMaskSamplingTests(unittest.TestCase):

    def test_rolled_mask_preserves_missing_count(self):
        source_mask = numpy.array([True, False, True, False, False])
        random_generator = numpy.random.default_rng(5)
        result = roll_missing_mask(source_mask, 5, random_generator)
        self.assertEqual(int(result.sum()), 2)
        self.assertEqual(len(result), 5)

    def test_consecutive_starts_skip_calendar_gaps(self):
        timestamps = pandas.to_datetime(
            [
                "2004-01-01 00:00",
                "2004-01-01 01:00",
                "2004-01-01 02:00",
                "2004-01-01 04:00",  # one-hour gap before this row
                "2004-01-01 05:00",
                "2004-01-01 06:00",
            ]
        )
        starts = find_consecutive_hour_starts(timestamps, 3)
        self.assertEqual(list(starts), [0, 3])

    def test_sampled_blocks_do_not_overlap(self):
        starts = numpy.arange(0, 60, dtype=int)
        random_generator = numpy.random.default_rng(9)
        mask = sample_non_overlapping_blocks(
            starts, block_length=3, target_point_count=12, random_generator=random_generator
        )
        self.assertEqual(len(mask), 62)
        self.assertTrue(bool(mask.dtype == bool))
        # every masked run must start and end at block boundaries
        run_start = None
        for position in range(len(mask)):
            if bool(mask[position]):
                if run_start is None:
                    run_start = position
            else:
                if run_start is not None:
                    self.assertEqual((position - run_start) % 3, 0)
                    run_start = None
        if run_start is not None:
            self.assertEqual((len(mask) - run_start) % 3, 0)

    def test_block_length_one_returns_all_positions(self):
        timestamps = pandas.date_range("2004-01-01", periods=5, freq="h")
        starts = find_consecutive_hour_starts(timestamps, 1)
        self.assertEqual(list(starts), [0, 1, 2, 3, 4])

    def test_non_consecutive_timestamps_give_no_longer_blocks(self):
        timestamps = pandas.to_datetime(
            ["2004-01-01 00:00", "2004-01-01 03:00", "2004-01-01 09:00"]
        )
        starts = find_consecutive_hour_starts(timestamps, 2)
        self.assertEqual(len(starts), 0)


if __name__ == "__main__":
    unittest.main()
