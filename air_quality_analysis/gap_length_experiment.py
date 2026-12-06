# controlled outage experiment: cut blocks of 1..24 hours out of rows
# where everything is known, fill with the notebook method, re-fit, and
# watch the interaction coefficient. only the sensor, temperature and
# humidity get knocked out, the reference analyzer stays observed so
# the outage stays one-sided

import math

import numpy
import pandas

from air_quality_analysis.block_mask_sampling import (
    find_consecutive_hour_starts,
    sample_non_overlapping_blocks,
)
from air_quality_analysis.interaction_design_matrix import (
    build_interaction_design_matrix,
)
from air_quality_analysis.notebook_style_imputation import (
    apply_notebook_style_imputation,
)
from air_quality_analysis.ordinary_least_squares import fit_ordinary_least_squares


def _root_mean_squared_error(predicted_values, true_values):
    if len(true_values) == 0:
        return float("nan")
    squared_errors = (predicted_values - true_values) ** 2
    return float(math.sqrt(float(squared_errors.mean())))


def run_gap_length_experiment(
    data_frame,
    sensor_column,
    reference_column,
    gap_lengths,
    repetitions,
    masked_fraction,
    seed,
):
    # masks about masked_fraction of the rows in non-overlapping blocks of
    # each gap length. returns (summary_frame, details_frame): one summary
    # row per gap length, one detail row per gap length and repetition.
    # raises when repetitions is below one or masked_fraction is outside (0, 1)
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    if masked_fraction <= 0.0 or masked_fraction >= 1.0:
        raise ValueError("masked_fraction must be between zero and one")

    random_generator = numpy.random.default_rng(seed)
    needed_columns = ["timestamp", sensor_column, reference_column, "T", "RH"]
    base = data_frame.loc[:, needed_columns].dropna()
    base = base.sort_values("timestamp").reset_index(drop=True)

    # the clean-data benchmark
    baseline_predictors, baseline_outcome, baseline_rows = (
        build_interaction_design_matrix(base, sensor_column, reference_column)
    )
    baseline_coefficients = fit_ordinary_least_squares(
        baseline_predictors, baseline_outcome
    )
    baseline_interaction_beta = float(
        baseline_coefficients["reference_by_humidity"]
    )

    base_sensor_values = base[sensor_column].to_numpy(dtype=float)
    true_first_difference_sd = float(
        numpy.std(numpy.diff(base_sensor_values), ddof=0)
    )
    target_point_count = max(1, int(round(masked_fraction * len(base))))

    records = []
    for gap_length_value in gap_lengths:
        gap_length = int(gap_length_value)
        start_positions = find_consecutive_hour_starts(
            base["timestamp"], gap_length
        )
        for repetition_index in range(repetitions):
            partial_mask = sample_non_overlapping_blocks(
                start_positions,
                gap_length,
                target_point_count,
                random_generator,
            )
            mask = numpy.zeros(len(base), dtype=bool)
            mask[: len(partial_mask)] = partial_mask

            artificial = base.copy()
            artificial.loc[mask, [sensor_column, "T", "RH"]] = numpy.nan
            imputed = apply_notebook_style_imputation(
                artificial, [sensor_column, "T", "RH"]
            )
            imputed = imputed.dropna(
                subset=[sensor_column, reference_column, "T", "RH"]
            )

            imputed_predictors, imputed_outcome, imputed_rows = (
                build_interaction_design_matrix(
                    imputed, sensor_column, reference_column
                )
            )
            imputed_coefficients = fit_ordinary_least_squares(
                imputed_predictors, imputed_outcome
            )
            imputed_interaction_beta = float(
                imputed_coefficients["reference_by_humidity"]
            )

            retained_index = imputed.index.to_numpy(dtype=int)
            retained_mask = mask[retained_index]
            retained_true_sensor = base_sensor_values[retained_index]
            imputed_sensor_values = imputed[sensor_column].to_numpy(dtype=float)

            # the reference analyzer is never masked in this experiment
            reference_mask = numpy.zeros(len(base), dtype=bool)

            sensor_masked_rmse = _root_mean_squared_error(
                imputed_sensor_values[retained_mask],
                retained_true_sensor[retained_mask],
            )

            # short-term variation after filling, relative to the truth
            imputed_first_difference_sd = float(
                numpy.std(numpy.diff(imputed_sensor_values), ddof=0)
            )
            if true_first_difference_sd == 0.0:
                first_difference_sd_ratio = float("nan")
            else:
                first_difference_sd_ratio = (
                    imputed_first_difference_sd / true_first_difference_sd
                )

            records.append(
                {
                    "gap_length_hours": gap_length,
                    "repetition": repetition_index + 1,
                    "masked_count": int(retained_mask.sum()),
                    "masked_fraction": float(retained_mask.mean()),
                    "baseline_interaction_beta": baseline_interaction_beta,
                    "imputed_interaction_beta": imputed_interaction_beta,
                    "interaction_bias": (
                        imputed_interaction_beta - baseline_interaction_beta
                    ),
                    "absolute_interaction_bias": abs(
                        imputed_interaction_beta - baseline_interaction_beta
                    ),
                    "sensor_masked_rmse": sensor_masked_rmse,
                    "first_difference_sd_ratio": first_difference_sd_ratio,
                    "reference_masked_count": int(
                        reference_mask[retained_index].sum()
                    ),
                }
            )

    details_frame = pandas.DataFrame(records)

    summary_rows = []
    for gap_length_value in gap_lengths:
        gap_length = int(gap_length_value)
        gap_rows = details_frame[details_frame["gap_length_hours"] == gap_length]
        summary_rows.append(
            {
                "sensor": sensor_column,
                "reference": reference_column,
                "gap_length_hours": gap_length,
                "repetitions": int(len(gap_rows)),
                "mean_masked_fraction": float(gap_rows["masked_fraction"].mean()),
                "baseline_interaction_beta": baseline_interaction_beta,
                "mean_imputed_interaction_beta": float(
                    gap_rows["imputed_interaction_beta"].mean()
                ),
                "mean_interaction_bias": float(gap_rows["interaction_bias"].mean()),
                "mean_absolute_interaction_bias": float(
                    gap_rows["absolute_interaction_bias"].mean()
                ),
                "interaction_bias_q025": float(
                    gap_rows["interaction_bias"].quantile(0.025)
                ),
                "interaction_bias_q975": float(
                    gap_rows["interaction_bias"].quantile(0.975)
                ),
                "mean_sensor_masked_rmse": float(
                    gap_rows["sensor_masked_rmse"].mean()
                ),
                "mean_first_difference_sd_ratio": float(
                    gap_rows["first_difference_sd_ratio"].mean()
                ),
            }
        )
    summary_frame = pandas.DataFrame(summary_rows)
    return summary_frame, details_frame
