# runs the whole analysis for the three sensor/reference pairs and
# writes every result file the report needs

import os

import numpy
import pandas

from air_quality_analysis.data_loading import load_air_quality
from air_quality_analysis.gap_length_experiment import run_gap_length_experiment
from air_quality_analysis.hac_lag_sensitivity import run_hac_lag_sensitivity
from air_quality_analysis.humidity_interaction_analysis import (
    analyze_humidity_interaction,
)
from air_quality_analysis.missingness_simulation_experiment import (
    run_missingness_simulation_experiment,
)
from air_quality_analysis.missingness_summary import summarize_missingness
from air_quality_analysis.p_value_adjustment import benjamini_hochberg_adjust
from air_quality_analysis.peak_masking_experiment import run_peak_masking_experiment
from air_quality_analysis.result_output import write_manifest, write_result_tables

SENSITIVITY_LAG_LIST = [24, 48, 168]

# the three sensor / reference pairs this study looks at
sensor_reference_pairs = [
    ("PT08.S1(CO)", "CO(GT)"),
    ("PT08.S3(NOx)", "NOx(GT)"),
    ("PT08.S4(NO2)", "NO2(GT)"),
]

# what the official files use for "no data"
missing_value_code = -200


def _build_audit_columns(pairs):
    # columns to audit for missing data: every sensor and reference
    # column plus the weather variables
    audit_columns = []
    for pair in pairs:
        sensor_column = pair[0]
        reference_column = pair[1]
        if sensor_column not in audit_columns:
            audit_columns.append(sensor_column)
        if reference_column not in audit_columns:
            audit_columns.append(reference_column)
    for column_name in ["T", "RH", "AH"]:
        if column_name not in audit_columns:
            audit_columns.append(column_name)
    return audit_columns


def run_full_analysis(
    data_path,
    output_directory,
    repetitions,
    seed,
    maximum_lag,
    gap_lengths,
    masked_fraction,
    pairs=None,
):
    # loads the data, then for each pair runs h1, the lag sensitivity,
    # and the three h2 experiments. writes nine csv tables plus the json
    # manifest and returns {file name: path} for all ten.
    # repetitions and seed feed the two simulation experiments; each pair
    # gets its own seed offset so pairs do not draw identical masks.
    # pairs defaults to the sensor / reference pairs above
    if pairs is None:
        pairs = sensor_reference_pairs

    data_frame = load_air_quality(data_path, missing_value_code=missing_value_code)

    missingness_frame = summarize_missingness(data_frame, _build_audit_columns(pairs))

    hypothesis_1_rows = []
    hypothesis_2_rows = []
    peak_summary_rows = []
    simulation_detail_frames = []
    peak_detail_frames = []
    gap_summary_frames = []
    gap_detail_frames = []
    sensitivity_rows = []

    for pair_index in range(len(pairs)):
        sensor_column = pairs[pair_index][0]
        reference_column = pairs[pair_index][1]

        hypothesis_1_summary, hypothesis_1_result = analyze_humidity_interaction(
            data_frame,
            sensor_column,
            reference_column,
            maximum_lag=maximum_lag,
        )
        hypothesis_1_rows.append(hypothesis_1_summary)

        pair_sensitivity = run_hac_lag_sensitivity(
            data_frame, sensor_column, reference_column, SENSITIVITY_LAG_LIST
        )
        pair_sensitivity.insert(0, "reference", reference_column)
        pair_sensitivity.insert(0, "sensor", sensor_column)
        for row_index in range(len(pair_sensitivity)):
            sensitivity_rows.append(pair_sensitivity.iloc[row_index].to_dict())

        hypothesis_2_summary, simulation_details = (
            run_missingness_simulation_experiment(
                data_frame,
                sensor_column,
                reference_column,
                repetitions=repetitions,
                seed=seed + pair_index,
            )
        )
        hypothesis_2_rows.append(hypothesis_2_summary)
        simulation_details.insert(0, "reference", reference_column)
        simulation_details.insert(0, "sensor", sensor_column)
        simulation_detail_frames.append(simulation_details)

        peak_summary, peak_details = run_peak_masking_experiment(
            data_frame,
            sensor_column,
            reference_column,
            peak_count=25,
            minimum_separation_hours=24,
        )
        peak_summary_rows.append(peak_summary)
        peak_details.insert(0, "reference", reference_column)
        peak_details.insert(0, "sensor", sensor_column)
        peak_detail_frames.append(peak_details)

        gap_summary, gap_details = run_gap_length_experiment(
            data_frame,
            sensor_column,
            reference_column,
            gap_lengths=gap_lengths,
            repetitions=repetitions,
            masked_fraction=masked_fraction,
            seed=seed + 1000 + pair_index,
        )
        gap_summary_frames.append(gap_summary)
        gap_details.insert(0, "reference", reference_column)
        gap_details.insert(0, "sensor", sensor_column)
        gap_detail_frames.append(gap_details)

    hypothesis_1_frame = pandas.DataFrame(hypothesis_1_rows)
    hypothesis_1_adjusted = benjamini_hochberg_adjust(
        hypothesis_1_frame["interaction_p_value"].to_numpy(dtype=float)
    )
    hypothesis_1_frame["interaction_p_value_bh"] = hypothesis_1_adjusted

    hypothesis_2_frame = pandas.DataFrame(hypothesis_2_rows)
    peak_summary_frame = pandas.DataFrame(peak_summary_rows)
    simulation_details_frame = pandas.concat(
        simulation_detail_frames, ignore_index=True
    )
    peak_details_frame = pandas.concat(peak_detail_frames, ignore_index=True)
    gap_summary_frame = pandas.concat(gap_summary_frames, ignore_index=True)
    gap_details_frame = pandas.concat(gap_detail_frames, ignore_index=True)

    # BH correction inside each lag group across the three pairs
    sensitivity_frame = pandas.DataFrame(sensitivity_rows)
    adjusted_values = numpy.empty(len(sensitivity_frame), dtype=float)
    for lag_value in SENSITIVITY_LAG_LIST:
        lag_row_indexes = []
        lag_p_values = []
        for row_index in range(len(sensitivity_frame)):
            if int(sensitivity_frame.loc[row_index, "hac_lags"]) == lag_value:
                lag_row_indexes.append(row_index)
                lag_p_values.append(
                    float(sensitivity_frame.loc[row_index, "interaction_p_value"])
                )
        lag_adjusted = benjamini_hochberg_adjust(lag_p_values)
        for position in range(len(lag_row_indexes)):
            adjusted_values[lag_row_indexes[position]] = lag_adjusted[position]
    sensitivity_frame["interaction_p_value_bh_within_lag"] = adjusted_values

    table_name_to_frame = {
        "hypothesis_1_humidity_interaction.csv": hypothesis_1_frame,
        "hypothesis_2_imputation_summary.csv": hypothesis_2_frame,
        "hypothesis_2_peak_summary.csv": peak_summary_frame,
        "imputation_simulation_details.csv": simulation_details_frame,
        "peak_masking_details.csv": peak_details_frame,
        "hypothesis_2_gap_length_summary.csv": gap_summary_frame,
        "gap_length_simulation_details.csv": gap_details_frame,
        "hypothesis_1_hac_sensitivity.csv": sensitivity_frame,
        "data_quality_summary.csv": missingness_frame,
    }

    written = write_result_tables(output_directory, table_name_to_frame)

    gap_lengths_manifest = []
    for gap_length_value in gap_lengths:
        gap_lengths_manifest.append(int(gap_length_value))

    manifest = {
        "data_path": os.path.abspath(data_path),
        "row_count": int(len(data_frame)),
        "timestamp_start": data_frame["timestamp"].min().isoformat(),
        "timestamp_end": data_frame["timestamp"].max().isoformat(),
        "pairs": dict(pairs),
        "repetitions": int(repetitions),
        "seed": int(seed),
        "hac_lags": int(maximum_lag),
        "hac_sensitivity_lags": SENSITIVITY_LAG_LIST,
        "controlled_gap_lengths_hours": gap_lengths_manifest,
        "controlled_masked_fraction": float(masked_fraction),
        "primary_humidity_variable": "RH",
        "missing_sentinel_converted_to_nan": missing_value_code,
        "notebook_imputation_order": [
            "date-level column mean",
            "chronological forward fill",
        ],
    }
    manifest_path = write_manifest(output_directory, manifest)
    written["analysis_manifest.json"] = manifest_path
    return written
