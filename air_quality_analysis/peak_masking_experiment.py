# peak stress test: remove a known sensor peak, fill the hole with the
# notebook method, and measure how much of the peak survives. a missing
# peak is the worst case for smoothing, so this is deliberately a stress
# test and not a claim about how often the real gaps hit peaks

import math

import numpy
import pandas

from air_quality_analysis.notebook_style_imputation import (
    apply_notebook_style_imputation,
)


def _find_peak_positions(values, peak_count, minimum_separation_hours):
    # a peak is a local max sitting above the 25h centered rolling median,
    # ranked by how far it sticks out above that baseline. picks at most
    # peak_count of them, keeping minimum_separation_hours between neighbors
    row_count = len(values)
    prominence = values.rolling(25, center=True, min_periods=12).median()
    candidates = []
    for position in range(1, row_count - 1):
        is_local_maximum = (
            float(values.iloc[position]) > float(values.iloc[position - 1])
            and float(values.iloc[position]) >= float(values.iloc[position + 1])
        )
        if not is_local_maximum:
            continue
        prominence_value = float(values.iloc[position]) - float(prominence.iloc[position])
        if numpy.isfinite(prominence_value) and prominence_value > 0.0:
            candidates.append((prominence_value, position))

    candidates.sort(reverse=True)

    selected = []
    for prominence_value, position in candidates:
        is_far_enough = True
        for existing_position in selected:
            if abs(position - existing_position) < minimum_separation_hours:
                is_far_enough = False
                break
        if is_far_enough:
            selected.append(position)
        if len(selected) >= peak_count:
            break

    selected.sort()
    return selected, prominence


def run_peak_masking_experiment(
    data_frame,
    sensor_column,
    reference_column,
    peak_count,
    minimum_separation_hours,
):
    # masks each selected peak one point at a time and refills it. the
    # peak excess is measured against the 25h rolling median around the
    # peak. returns (summary, details), one detail row per masked peak.
    # raises when no eligible peak is found
    needed_columns = ["timestamp", sensor_column, reference_column, "T", "RH"]
    base = data_frame.loc[:, needed_columns].dropna()
    base = base.sort_values("timestamp").reset_index(drop=True)

    values = base[sensor_column].astype(float)
    selected_positions, prominence = _find_peak_positions(
        values, peak_count, minimum_separation_hours
    )
    if len(selected_positions) == 0:
        raise ValueError("No eligible peaks found for {}".format(sensor_column))

    masked = base.copy()
    masked.loc[selected_positions, sensor_column] = numpy.nan
    imputed = apply_notebook_style_imputation(masked, [sensor_column])

    local_baseline = values.rolling(25, center=True, min_periods=12).median()

    rows = []
    for position in selected_positions:
        true_peak = float(base.loc[position, sensor_column])
        imputed_peak = float(imputed.loc[position, sensor_column])
        baseline_value = float(local_baseline.iloc[position])
        true_peak_excess = true_peak - baseline_value
        imputed_peak_excess = imputed_peak - baseline_value
        if true_peak_excess == 0.0:
            peak_excess_retention = float("nan")
            peak_excess_attenuation = float("nan")
        else:
            peak_excess_retention = imputed_peak_excess / true_peak_excess
            peak_excess_attenuation = 1.0 - peak_excess_retention
        rows.append(
            {
                "timestamp": base.loc[position, "timestamp"],
                "true_peak": true_peak,
                "imputed_peak": imputed_peak,
                "local_25h_median": baseline_value,
                "true_peak_excess": true_peak_excess,
                "imputed_peak_excess": imputed_peak_excess,
                "peak_excess_retention": peak_excess_retention,
                "peak_excess_attenuation": peak_excess_attenuation,
            }
        )

    details = pandas.DataFrame(rows)
    reduced_count = 0
    for row_index in range(len(details)):
        if float(details.loc[row_index, "imputed_peak"]) < float(
            details.loc[row_index, "true_peak"]
        ):
            reduced_count = reduced_count + 1

    summary = {
        "sensor": sensor_column,
        "reference": reference_column,
        "masked_peak_count": int(len(details)),
        "median_peak_excess_retention": float(
            details["peak_excess_retention"].median()
        ),
        "median_peak_excess_attenuation": float(
            details["peak_excess_attenuation"].median()
        ),
        "mean_peak_excess_attenuation": float(
            details["peak_excess_attenuation"].mean()
        ),
        "fraction_of_peaks_reduced": float(reduced_count) / float(len(details)),
    }
    return summary, details
