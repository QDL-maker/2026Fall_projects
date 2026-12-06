# second missingness experiment: take rows where everything is known,
# punch artificial gaps into them using the real missingness patterns
# rolled to new positions, fill the gaps notebook style, then watch how
# far the humidity interaction drifts from the value on the clean rows

import math

import numpy
import pandas

from air_quality_analysis.block_mask_sampling import roll_missing_mask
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


def run_missingness_simulation_experiment(
    data_frame, sensor_column, reference_column, repetitions, seed
):
    # one roll of the masks per repetition. returns (summary, details):
    # details has a row per repetition with the coefficient drift and the
    # fill errors, summary averages those rows and adds a few quantiles.
    # seed keeps the whole thing reproducible
    random_generator = numpy.random.default_rng(seed)
    needed_columns = ["timestamp", sensor_column, reference_column, "T", "RH"]
    base = data_frame.loc[:, needed_columns].dropna()
    base = base.sort_values("timestamp").reset_index(drop=True)

    # the answer on clean data, the benchmark for every repetition
    baseline_predictors, baseline_outcome, baseline_rows = (
        build_interaction_design_matrix(base, sensor_column, reference_column)
    )
    baseline_coefficients = fit_ordinary_least_squares(
        baseline_predictors, baseline_outcome
    )
    baseline_interaction_beta = float(
        baseline_coefficients["reference_by_humidity"]
    )

    # the real missingness patterns, one for the sensor side and one for
    # the reference analyzer
    source_sensor_environment_mask = data_frame[sensor_column].isna().to_numpy()
    source_reference_mask = data_frame[reference_column].isna().to_numpy()

    base_sensor_values = base[sensor_column].to_numpy(dtype=float)
    base_reference_values = base[reference_column].to_numpy(dtype=float)

    records = []
    for repetition_index in range(repetitions):
        artificial = base.copy()
        sensor_environment_mask = roll_missing_mask(
            source_sensor_environment_mask, len(base), random_generator
        )
        reference_mask = roll_missing_mask(
            source_reference_mask, len(base), random_generator
        )
        artificial.loc[sensor_environment_mask, [sensor_column, "T", "RH"]] = numpy.nan
        artificial.loc[reference_mask, reference_column] = numpy.nan

        imputed = apply_notebook_style_imputation(
            artificial, [sensor_column, reference_column, "T", "RH"]
        )
        imputed = imputed.dropna(
            subset=[sensor_column, reference_column, "T", "RH"]
        )

        imputed_predictors, imputed_outcome, imputed_rows = (
            build_interaction_design_matrix(imputed, sensor_column, reference_column)
        )
        imputed_coefficients = fit_ordinary_least_squares(
            imputed_predictors, imputed_outcome
        )
        imputed_interaction_beta = float(
            imputed_coefficients["reference_by_humidity"]
        )

        # compare filled vs true values at the spots we knocked out
        retained_positions = imputed.index.to_numpy(dtype=int)
        sensor_mask_retained = sensor_environment_mask[retained_positions]
        reference_mask_retained = reference_mask[retained_positions]
        true_sensor_retained = base_sensor_values[retained_positions]
        true_reference_retained = base_reference_values[retained_positions]
        filled_sensor = imputed[sensor_column].to_numpy(dtype=float)
        filled_reference = imputed[reference_column].to_numpy(dtype=float)

        sensor_masked_rmse = _root_mean_squared_error(
            filled_sensor[sensor_mask_retained],
            true_sensor_retained[sensor_mask_retained],
        )
        reference_masked_rmse = _root_mean_squared_error(
            filled_reference[reference_mask_retained],
            true_reference_retained[reference_mask_retained],
        )

        # how much of the original spread survives the filling
        true_sensor_scale = float(numpy.std(true_sensor_retained, ddof=0))
        filled_sensor_scale = float(numpy.std(filled_sensor, ddof=0))
        if true_sensor_scale == 0.0:
            sensor_sd_ratio = float("nan")
            sensor_q95_ratio = float("nan")
        else:
            sensor_sd_ratio = filled_sensor_scale / true_sensor_scale
            true_q95 = float(numpy.quantile(true_sensor_retained, 0.95))
            filled_q95 = float(numpy.quantile(filled_sensor, 0.95))
            if true_q95 == 0.0:
                sensor_q95_ratio = float("nan")
            else:
                sensor_q95_ratio = filled_q95 / true_q95

        records.append(
            {
                "repetition": repetition_index + 1,
                "n_after_imputation": len(imputed),
                "baseline_interaction_beta": baseline_interaction_beta,
                "imputed_interaction_beta": imputed_interaction_beta,
                "interaction_bias": (
                    imputed_interaction_beta - baseline_interaction_beta
                ),
                "absolute_interaction_bias": abs(
                    imputed_interaction_beta - baseline_interaction_beta
                ),
                "sensor_sd_ratio_imputed_to_true": sensor_sd_ratio,
                "sensor_q95_ratio_imputed_to_true": sensor_q95_ratio,
                "sensor_masked_rmse": sensor_masked_rmse,
                "reference_masked_rmse": reference_masked_rmse,
                "sensor_masked_count": int(sensor_mask_retained.sum()),
                "reference_masked_count": int(reference_mask_retained.sum()),
            }
        )

    details = pandas.DataFrame(records)
    summary = {
        "sensor": sensor_column,
        "reference": reference_column,
        "repetitions": repetitions,
        "baseline_interaction_beta": baseline_interaction_beta,
        "mean_imputed_interaction_beta": float(
            details["imputed_interaction_beta"].mean()
        ),
        "mean_interaction_bias": float(details["interaction_bias"].mean()),
        "mean_absolute_interaction_bias": float(
            details["absolute_interaction_bias"].mean()
        ),
        "interaction_bias_q025": float(details["interaction_bias"].quantile(0.025)),
        "interaction_bias_q975": float(details["interaction_bias"].quantile(0.975)),
        "mean_sensor_sd_ratio": float(
            details["sensor_sd_ratio_imputed_to_true"].mean()
        ),
        "mean_sensor_q95_ratio": float(
            details["sensor_q95_ratio_imputed_to_true"].mean()
        ),
        "mean_sensor_masked_rmse": float(details["sensor_masked_rmse"].mean()),
        "mean_reference_masked_rmse": float(
            details["reference_masked_rmse"].mean()
        ),
    }
    return summary, details
