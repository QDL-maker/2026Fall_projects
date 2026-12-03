# tests for the notebook-style fill

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.notebook_style_imputation import (
    apply_notebook_style_imputation,
)


def _build_frame_with_gap():
    timestamps = pandas.to_datetime(
        [
            "2004-01-01 00:00",
            "2004-01-01 01:00",
            "2004-01-01 02:00",
            "2004-01-02 00:00",
        ]
    )
    data_frame = pandas.DataFrame(
        {
            "timestamp": timestamps,
            "value": [1.0, numpy.nan, 3.0, numpy.nan],
            "other": [10.0, 20.0, 30.0, 40.0],
        }
    )
    return data_frame


class NotebookStyleImputationTests(unittest.TestCase):

    def test_date_mean_fills_within_day(self):
        data_frame = _build_frame_with_gap()
        result = apply_notebook_style_imputation(data_frame, ["value"])
        self.assertAlmostEqual(float(result.loc[1, "value"]), 2.0)

    def test_forward_fill_handles_all_missing_day(self):
        timestamps = pandas.to_datetime(
            [
                "2004-01-01 00:00",
                "2004-01-01 01:00",
                "2004-01-02 00:00",
                "2004-01-02 01:00",
            ]
        )
        data_frame = pandas.DataFrame(
            {
                "timestamp": timestamps,
                "value": [5.0, 7.0, numpy.nan, numpy.nan],
            }
        )
        result = apply_notebook_style_imputation(data_frame, ["value"])
        self.assertAlmostEqual(float(result.loc[2, "value"]), 7.0)
        self.assertAlmostEqual(float(result.loc[3, "value"]), 7.0)

    def test_unlisted_columns_are_untouched(self):
        data_frame = _build_frame_with_gap()
        result = apply_notebook_style_imputation(data_frame, ["value"])
        self.assertAlmostEqual(float(result.loc[0, "other"]), 10.0)
        self.assertAlmostEqual(float(result.loc[3, "other"]), 40.0)


if __name__ == "__main__":
    unittest.main()
