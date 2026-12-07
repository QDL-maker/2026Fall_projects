# tests for the HAC lag sensitivity

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.hac_lag_sensitivity import run_hac_lag_sensitivity


def _build_autocorrelated_frame(row_count):
    random_generator = numpy.random.default_rng(61)
    timestamps = pandas.date_range("2004-01-01", periods=row_count, freq="h")
    reference = random_generator.normal(size=row_count)
    humidity = 50.0 + 10.0 * random_generator.normal(size=row_count)
    temperature = 15.0 + 5.0 * random_generator.normal(size=row_count)
    noise = numpy.zeros(row_count, dtype=float)
    noise[0] = random_generator.normal()
    for index in range(1, row_count):
        noise[index] = 0.9 * noise[index - 1] + random_generator.normal()
    sensor = reference + 0.2 * reference * ((humidity - 50.0) / 10.0) + noise
    data_frame = pandas.DataFrame(
        {
            "timestamp": timestamps,
            "sensor": sensor,
            "reference": reference,
            "T": temperature,
            "RH": humidity,
        }
    )
    return data_frame


class HacLagSensitivityTests(unittest.TestCase):

    def test_one_row_per_lag(self):
        data_frame = _build_autocorrelated_frame(480)
        result = run_hac_lag_sensitivity(
            data_frame, "sensor", "reference", lag_list=[2, 24]
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(sorted(result["hac_lags"].tolist()), [2, 24])

    def test_beta_is_identical_across_lags(self):
        data_frame = _build_autocorrelated_frame(480)
        result = run_hac_lag_sensitivity(
            data_frame, "sensor", "reference", lag_list=[2, 24, 48]
        )
        beta_values = result["interaction_beta"].to_numpy(dtype=float)
        for index in range(1, len(beta_values)):
            self.assertAlmostEqual(float(beta_values[index]), float(beta_values[0]))

    def test_standard_error_grows_with_lag_on_autocorrelated_data(self):
        data_frame = _build_autocorrelated_frame(480)
        result = run_hac_lag_sensitivity(
            data_frame, "sensor", "reference", lag_list=[2, 24]
        )
        se_values = result["interaction_hac_se"].to_numpy(dtype=float)
        self.assertGreater(float(se_values[1]), float(se_values[0]))

    def test_p_value_between_zero_and_one(self):
        data_frame = _build_autocorrelated_frame(480)
        result = run_hac_lag_sensitivity(
            data_frame, "sensor", "reference", lag_list=[2, 24]
        )
        for row_index in range(len(result)):
            p_value = float(result.loc[row_index, "interaction_p_value"])
            self.assertGreaterEqual(p_value, 0.0)
            self.assertLessEqual(p_value, 1.0)


if __name__ == "__main__":
    unittest.main()
