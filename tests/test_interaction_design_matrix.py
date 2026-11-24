# tests for the design matrix builder

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.interaction_design_matrix import (
    build_interaction_design_matrix,
)


def _build_synthetic_frame(row_count, interaction_strength):
    random_generator = numpy.random.default_rng(11)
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


class InteractionDesignMatrixTests(unittest.TestCase):

    def test_design_matrix_contains_interaction_column(self):
        data_frame = _build_synthetic_frame(240, 0.4)
        predictors, outcome, complete_rows = build_interaction_design_matrix(
            data_frame, "sensor", "reference"
        )
        self.assertIn("reference_by_humidity", predictors.columns)
        self.assertIn("intercept", predictors.columns)
        self.assertEqual(len(outcome), len(complete_rows))

    def test_rows_with_missing_values_are_excluded(self):
        data_frame = _build_synthetic_frame(240, 0.4)
        data_frame.loc[0, "sensor"] = numpy.nan
        data_frame.loc[1, "RH"] = numpy.nan
        predictors, outcome, complete_rows = build_interaction_design_matrix(
            data_frame, "sensor", "reference"
        )
        self.assertEqual(len(complete_rows), 238)
        self.assertEqual(len(predictors), 238)

    def test_quadratic_terms_are_present(self):
        data_frame = _build_synthetic_frame(240, 0.4)
        predictors, outcome, complete_rows = build_interaction_design_matrix(
            data_frame, "sensor", "reference"
        )
        self.assertIn("reference_z_squared", predictors.columns)
        self.assertIn("temperature_z_squared", predictors.columns)

    def test_synthetic_interaction_is_recoverable(self):
        data_frame = _build_synthetic_frame(240, 0.4)
        predictors, outcome, complete_rows = build_interaction_design_matrix(
            data_frame, "sensor", "reference"
        )
        predictor_values = predictors.to_numpy(dtype=float)
        outcome_values = outcome.to_numpy(dtype=float)
        coefficients, residuals, rank, singular_values = numpy.linalg.lstsq(
            predictor_values, outcome_values, rcond=None
        )
        column_names = list(predictors.columns)
        interaction_position = column_names.index("reference_by_humidity")
        self.assertGreater(coefficients[interaction_position], 0.2)


if __name__ == "__main__":
    unittest.main()
