# writing the result tables and the run manifest to disk

import json
import os

import pandas


def write_result_tables(output_directory, table_name_to_frame):
    # one csv per entry in the dict, the folder gets created when it is
    # missing. returns {file name: full path} and raises on an empty dict
    if len(table_name_to_frame) == 0:
        raise ValueError("No result tables to write")
    if not os.path.isdir(output_directory):
        os.makedirs(output_directory)

    written = {}
    for file_name in sorted(table_name_to_frame.keys()):
        frame = table_name_to_frame[file_name]
        file_path = os.path.join(output_directory, file_name)
        frame.to_csv(file_path, index=False)
        written[file_name] = file_path
    return written


def write_manifest(output_directory, manifest):
    # the reproducibility manifest goes to analysis_manifest.json,
    # indented so it diffs nicely. returns the path
    if not os.path.isdir(output_directory):
        os.makedirs(output_directory)
    manifest_path = os.path.join(output_directory, "analysis_manifest.json")
    manifest_text = json.dumps(manifest, indent=2)
    manifest_file = open(manifest_path, "w", encoding="utf-8")
    try:
        manifest_file.write(manifest_text)
    finally:
        manifest_file.close()
    return manifest_path
