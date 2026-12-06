# tests for the missingness simulation experiment

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.missingness_simulation_experiment import (
    run_missingness_simulation_experiment,
)


def _build_synthetic_frame(row_count):
    random_generator = numpy.random.default_rng(31)
    timestamps = pandas.date_range("2004-01-01", periods=row_count, freq="h")
    reference = random_generator.normal(size=row_count)
    humidity = 50.0 + 10.0 * random_generator.normal(size=row_count)
    temperature = 15.0 + 5.0 * random_generator.normal(size=row_count)
    sensor = reference + 0.3 * reference * ((humidity - 50.0) / 10.0)
    sensor = sensor + random_generator.normal(scale=0.1, size=row_count)
    data_frame = pandas.DataFrame(
        {
            "timestamp": timestamps,
            "sensor": sensor,
            "reference": reference,
            "T": temperature,
            "RH": humidity,
        }
    )
    # seed a real missingness pattern for the masks to roll
    data_frame.loc[5, "sensor"] = numpy.nan
    data_frame.loc[6, "sensor"] = numpy.nan
    data_frame.loc[20, "reference"] = numpy.nan
    return data_frame


class MissingnessSimulationExperimentTests(unittest.TestCase):

    def test_details_row_count_matches_repetitions(self):
        data_frame = _build_synthetic_frame(240)
        summary, details = run_missingness_simulation_experiment(
            data_frame, "sensor", "reference", repetitions=4, seed=1
        )
        self.assertEqual(len(details), 4)

    def test_bias_is_baseline_relative(self):
        data_frame = _build_synthetic_frame(240)
        summary, details = run_missingness_simulation_experiment(
            data_frame, "sensor", "reference", repetitions=4, seed=1
        )
        for row_index in range(len(details)):
            baseline = float(details.loc[row_index, "baseline_interaction_beta"])
            imputed = float(details.loc[row_index, "imputed_interaction_beta"])
            bias = float(details.loc[row_index, "interaction_bias"])
            self.assertAlmostEqual(bias, imputed - baseline)

    def test_seed_reproduces_identical_results(self):
        data_frame = _build_synthetic_frame(240)
        summary_a, details_a = run_missingness_simulation_experiment(
            data_frame, "sensor", "reference", repetitions=3, seed=42
        )
        summary_b, details_b = run_missingness_simulation_experiment(
            data_frame, "sensor", "reference", repetitions=3, seed=42
        )
        numpy.testing.assert_allclose(
            details_a["imputed_interaction_beta"].to_numpy(dtype=float),
            details_b["imputed_interaction_beta"].to_numpy(dtype=float),
            rtol=0,
            atol=0,
        )

    def test_details_columns_are_complete(self):
        data_frame = _build_synthetic_frame(240)
        summary, details = run_missingness_simulation_experiment(
            data_frame, "sensor", "reference", repetitions=2, seed=1
        )
        expected_columns = [
            "repetition",
            "n_after_imputation",
            "baseline_interaction_beta",
            "imputed_interaction_beta",
            "interaction_bias",
            "absolute_interaction_bias",
            "sensor_sd_ratio_imputed_to_true",
            "sensor_q95_ratio_imputed_to_true",
            "sensor_masked_rmse",
            "reference_masked_rmse",
            "sensor_masked_count",
            "reference_masked_count",
        ]
        for column_name in expected_columns:
            self.assertIn(column_name, details.columns)


if __name__ == "__main__":
    unittest.main()
