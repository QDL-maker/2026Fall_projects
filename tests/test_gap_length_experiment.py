# tests for the gap length experiment

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.block_mask_sampling import (
    find_consecutive_hour_starts,
    sample_non_overlapping_blocks,
)
from air_quality_analysis.gap_length_experiment import run_gap_length_experiment
from air_quality_analysis.interaction_design_matrix import (
    build_interaction_design_matrix,
)
from air_quality_analysis.notebook_style_imputation import (
    apply_notebook_style_imputation,
)
from air_quality_analysis.ordinary_least_squares import fit_ordinary_least_squares


def _build_synthetic_frame(row_count):
    random_generator = numpy.random.default_rng(41)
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
    return data_frame


class GapLengthExperimentTests(unittest.TestCase):

    def test_summary_has_one_row_per_gap_length(self):
        data_frame = _build_synthetic_frame(24 * 30)
        summary_frame, details_frame = run_gap_length_experiment(
            data_frame,
            "sensor",
            "reference",
            gap_lengths=[1, 6],
            repetitions=3,
            masked_fraction=0.05,
            seed=17,
        )
        self.assertEqual(sorted(summary_frame["gap_length_hours"].tolist()), [1, 6])
        self.assertEqual(len(details_frame), 6)

    def test_reference_column_stays_observed(self):
        data_frame = _build_synthetic_frame(24 * 30)
        summary_frame, details_frame = run_gap_length_experiment(
            data_frame,
            "sensor",
            "reference",
            gap_lengths=[3],
            repetitions=1,
            masked_fraction=0.05,
            seed=17,
        )
        # independently replay the seeded mask and refit with the reference
        # analyzer kept observed; a run that masks or refills the reference
        # column cannot reproduce this coefficient
        needed_columns = ["timestamp", "sensor", "reference", "T", "RH"]
        base = data_frame.loc[:, needed_columns].dropna()
        base = base.sort_values("timestamp").reset_index(drop=True)
        random_generator = numpy.random.default_rng(17)
        start_positions = find_consecutive_hour_starts(base["timestamp"], 3)
        target_point_count = max(1, int(round(0.05 * len(base))))
        partial_mask = sample_non_overlapping_blocks(
            start_positions, 3, target_point_count, random_generator
        )
        mask = numpy.zeros(len(base), dtype=bool)
        mask[: len(partial_mask)] = partial_mask
        artificial = base.copy()
        artificial.loc[mask, ["sensor", "T", "RH"]] = numpy.nan
        imputed = apply_notebook_style_imputation(
            artificial, ["sensor", "T", "RH"]
        )
        imputed = imputed.dropna(
            subset=["sensor", "reference", "T", "RH"]
        )
        predictors, outcome, complete_rows = build_interaction_design_matrix(
            imputed, "sensor", "reference"
        )
        coefficients = fit_ordinary_least_squares(predictors, outcome)
        expected_beta = float(coefficients["reference_by_humidity"])
        self.assertAlmostEqual(
            float(details_frame.loc[0, "imputed_interaction_beta"]),
            expected_beta,
            places=12,
        )
        self.assertGreater(int(details_frame.loc[0, "masked_count"]), 0)
        self.assertGreater(int(len(imputed)), 0)

    def test_first_difference_ratio_reported(self):
        data_frame = _build_synthetic_frame(24 * 30)
        summary_frame, details_frame = run_gap_length_experiment(
            data_frame,
            "sensor",
            "reference",
            gap_lengths=[6],
            repetitions=2,
            masked_fraction=0.05,
            seed=17,
        )
        self.assertIn("mean_first_difference_sd_ratio", summary_frame.columns)
        self.assertGreater(
            float(summary_frame.loc[0, "mean_first_difference_sd_ratio"]), 0.0
        )


if __name__ == "__main__":
    unittest.main()
