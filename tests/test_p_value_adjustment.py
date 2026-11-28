# tests for the benjamini-hochberg adjustment

import os
import sys
import unittest

import numpy

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.p_value_adjustment import benjamini_hochberg_adjust


class PValueAdjustmentTests(unittest.TestCase):

    def test_known_three_value_example(self):
        adjusted = benjamini_hochberg_adjust([0.03, 0.001, 0.2])
        numpy.testing.assert_allclose(adjusted, [0.045, 0.003, 0.2], rtol=0, atol=1e-12)

    def test_step_up_monotonicity_correction(self):
        # without the cumulative-minimum step the first value would be 0.6
        adjusted = benjamini_hochberg_adjust([0.3, 0.4])
        numpy.testing.assert_allclose(adjusted, [0.4, 0.4], rtol=0, atol=1e-12)
        adjusted_backwards = benjamini_hochberg_adjust([0.04, 0.03])
        numpy.testing.assert_allclose(
            adjusted_backwards, [0.04, 0.04], rtol=0, atol=1e-12
        )

    def test_values_are_clipped_to_one(self):
        # raw step-up values are 1.5, 0.9, 0.7 before correction and clipping
        adjusted = benjamini_hochberg_adjust([0.5, 0.6, 0.7])
        numpy.testing.assert_allclose(adjusted, [0.7, 0.7, 0.7], rtol=0, atol=1e-12)
        self.assertLessEqual(float(adjusted.max()), 1.0)

    def test_out_of_range_input_raises_error(self):
        with self.assertRaises(ValueError):
            benjamini_hochberg_adjust([0.1, 1.5])
        with self.assertRaises(ValueError):
            benjamini_hochberg_adjust([0.1, -0.2])


if __name__ == "__main__":
    unittest.main()
