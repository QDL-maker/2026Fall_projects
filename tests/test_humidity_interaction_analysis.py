# tests for the humidity interaction analysis

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.humidity_interaction_analysis import (
    analyze_humidity_interaction,
)


def _build_synthetic_frame(row_count, interaction_strength):
    random_generator = numpy.random.default_rng(23)
    timestamps = pandas.date_range("2004-01-01", periods=row_count, freq="h")
    reference = random_generator.normal(size=row_count)
    humidity = 50.0 + 10.0 * random_generator.normal(size=row_count)
    temperature = 15.0 + 5.0 * random_generator.normal(size=row_count)
    sensor = reference + interaction_strength * reference * (
        (humidity - 50.0) / 10.0
    ) + random_generator.normal(scale=0.1, size=row_count)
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


EXPECTED_KEYS = [
    "sensor",
    "reference",
    "n_observations",
    "r_squared",
    "reference_slope_at_mean_humidity",
    "interaction_beta",
    "interaction_hac_se",
    "interaction_p_value",
    "interaction_ci_low",
    "interaction_ci_high",
    "reference_slope_at_low_humidity_minus_1sd",
    "reference_slope_at_high_humidity_plus_1sd",
    "condition_number",
    "hac_lags",
]


class HumidityInteractionAnalysisTests(unittest.TestCase):

    def test_summary_contains_all_keys(self):
        data_frame = _build_synthetic_frame(240, 0.4)
        summary, result = analyze_humidity_interaction(
            data_frame, "sensor", "reference", maximum_lag=24
        )
        for key in EXPECTED_KEYS:
            self.assertIn(key, summary)

    def test_interaction_p_value_between_zero_and_one(self):
        data_frame = _build_synthetic_frame(240, 0.4)
        summary, result = analyze_humidity_interaction(
            data_frame, "sensor", "reference", maximum_lag=24
        )
        p_value = float(summary["interaction_p_value"])
        self.assertGreaterEqual(p_value, 0.0)
        self.assertLessEqual(p_value, 1.0)

    def test_slope_at_high_humidity_exceeds_slope_at_low_humidity_for_positive_interaction(
        self,
    ):
        data_frame = _build_synthetic_frame(240, 0.4)
        summary, result = analyze_humidity_interaction(
            data_frame, "sensor", "reference", maximum_lag=24
        )
        self.assertGreater(
            float(summary["reference_slope_at_high_humidity_plus_1sd"]),
            float(summary["reference_slope_at_low_humidity_minus_1sd"]),
        )


if __name__ == "__main__":
    unittest.main()
