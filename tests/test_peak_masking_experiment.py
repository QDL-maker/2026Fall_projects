# tests for the peak masking experiment

import os
import sys
import unittest

import numpy
import pandas

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from air_quality_analysis.peak_masking_experiment import run_peak_masking_experiment


def _build_frame_with_peaks():
    row_count = 24 * 30
    timestamps = pandas.date_range("2004-01-01", periods=row_count, freq="h")
    sensor = numpy.full(row_count, 50.0)
    # plant sharp peaks on a flat baseline; 510 is only 10 hours from 500
    peak_positions = [100, 300, 500, 510]
    peak_heights = [30.0, 30.0, 30.0, 25.0]
    for index in range(len(peak_positions)):
        sensor[peak_positions[index]] = sensor[peak_positions[index]] + peak_heights[index]
    reference = sensor * 0.9
    data_frame = pandas.DataFrame(
        {
            "timestamp": timestamps,
            "sensor": sensor,
            "reference": reference,
            "T": numpy.full(row_count, 15.0),
            "RH": numpy.full(row_count, 50.0),
        }
    )
    return data_frame


class PeakMaskingExperimentTests(unittest.TestCase):

    def test_peak_masking_touches_only_sensor_column(self):
        data_frame = _build_frame_with_peaks()
        reference_before = data_frame["reference"].copy()
        temperature_before = data_frame["T"].copy()
        humidity_before = data_frame["RH"].copy()
        summary, details = run_peak_masking_experiment(
            data_frame, "sensor", "reference", peak_count=3, minimum_separation_hours=24
        )
        # the input frame must not be mutated
        numpy.testing.assert_array_equal(
            data_frame["reference"].to_numpy(dtype=float),
            reference_before.to_numpy(dtype=float),
        )
        numpy.testing.assert_array_equal(
            data_frame["T"].to_numpy(dtype=float),
            temperature_before.to_numpy(dtype=float),
        )
        numpy.testing.assert_array_equal(
            data_frame["RH"].to_numpy(dtype=float),
            humidity_before.to_numpy(dtype=float),
        )
        self.assertEqual(len(details), 3)

    def test_attenuation_between_zero_and_one_for_smoothed_peak(self):
        data_frame = _build_frame_with_peaks()
        summary, details = run_peak_masking_experiment(
            data_frame, "sensor", "reference", peak_count=3, minimum_separation_hours=24
        )
        for row_index in range(len(details)):
            attenuation = float(details.loc[row_index, "peak_excess_attenuation"])
            self.assertGreaterEqual(attenuation, 0.0)
            self.assertLessEqual(attenuation, 1.0)
        # the notebook fill first removes the peak, then uses the day mean
        # of the remaining 23 values (all 50.0), so the excess is fully gone
        self.assertAlmostEqual(float(details.loc[0, "imputed_peak_excess"]), 0.0)
        self.assertAlmostEqual(float(details.loc[0, "true_peak_excess"]), 30.0)
        self.assertAlmostEqual(float(details.loc[0, "peak_excess_attenuation"]), 1.0)

    def test_selected_peaks_respect_minimum_separation(self):
        data_frame = _build_frame_with_peaks()
        summary, details = run_peak_masking_experiment(
            data_frame, "sensor", "reference", peak_count=25, minimum_separation_hours=24
        )
        # the peak at hour 510 must be rejected: it is only 10 h from hour 500
        self.assertEqual(len(details), 3)
        peak_times = pandas.to_datetime(details["timestamp"])
        peak_times = peak_times.sort_values()
        peak_time_values = list(peak_times)
        for index in range(1, len(peak_time_values)):
            gap_hours = (
                peak_time_values[index] - peak_time_values[index - 1]
            ).total_seconds() / 3600.0
            self.assertGreaterEqual(gap_hours, 24.0)

    def test_sensor_fill_ignores_reference_and_environment_columns(self):
        data_frame = _build_frame_with_peaks()
        altered_frame = data_frame.copy()
        altered_frame["reference"] = 7.0 * altered_frame["sensor"] + 3.0
        altered_frame["T"] = 99.0
        altered_frame["RH"] = 1.0
        summary_a, details_a = run_peak_masking_experiment(
            data_frame, "sensor", "reference", peak_count=3, minimum_separation_hours=24
        )
        summary_b, details_b = run_peak_masking_experiment(
            altered_frame, "sensor", "reference", peak_count=3, minimum_separation_hours=24
        )
        sensor_derived_columns = [
            "true_peak",
            "imputed_peak",
            "local_25h_median",
            "true_peak_excess",
            "imputed_peak_excess",
            "peak_excess_retention",
            "peak_excess_attenuation",
        ]
        for column_name in sensor_derived_columns:
            numpy.testing.assert_allclose(
                details_a[column_name].to_numpy(dtype=float),
                details_b[column_name].to_numpy(dtype=float),
                rtol=0,
                atol=0,
            )

    def test_imputed_peak_uses_date_mean_of_remaining_values(self):
        row_count = 72
        timestamps = pandas.date_range("2004-01-01", periods=row_count, freq="h")
        sensor = numpy.zeros(row_count, dtype=float)
        for row_index in range(row_count):
            sensor[row_index] = float(row_index % 24)
        sensor[36] = 100.0
        data_frame = pandas.DataFrame(
            {
                "timestamp": timestamps,
                "sensor": sensor,
                "reference": sensor * 0.9,
                "T": numpy.full(row_count, 15.0),
                "RH": numpy.full(row_count, 50.0),
            }
        )
        summary, details = run_peak_masking_experiment(
            data_frame, "sensor", "reference", peak_count=1, minimum_separation_hours=24
        )
        # day of the peak is row 24..47; the peak row is excluded from the mean
        day_total = 0.0
        day_count = 0
        for row_index in range(24, 48):
            if row_index == 36:
                continue
            day_total = day_total + float(data_frame.loc[row_index, "sensor"])
            day_count = day_count + 1
        expected_imputed_peak = day_total / day_count
        self.assertNotAlmostEqual(expected_imputed_peak, 11.0)
        self.assertAlmostEqual(
            float(details.loc[0, "imputed_peak"]), expected_imputed_peak, places=10
        )


if __name__ == "__main__":
    unittest.main()
