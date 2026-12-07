# test 17 - writing result tables and the manifest
# run it with:  python test_17_result_output.py
# writes a small table and a manifest into a temp folder and reads them back

import json
import os
import shutil
import sys
import tempfile

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

import pandas

from air_quality_analysis.result_output import write_manifest, write_result_tables

# a tiny fake result table
table_frame = pandas.DataFrame(
    {
        "sensor": ["PT08.S1(CO)", "PT08.S3(NOx)"],
        "interaction_beta": [0.0177, 0.0527],
        "interaction_p_value": [0.1178, 0.0073],
    }
)

manifest = {
    "seed": 597,
    "repetitions": 2,
    "row_count": 9357,
}

output_directory = tempfile.mkdtemp()
written = write_result_tables(output_directory, {"hypothesis_1_table.csv": table_frame})
manifest_path = write_manifest(output_directory, manifest)

print("=== written files ===")
file_names = sorted(written.keys())
for file_name in file_names:
    file_path = written[file_name]
    size = os.path.getsize(file_path)
    print("   ", file_name, "(", size, "bytes )")

print()
print("manifest path:", manifest_path)

# read the csv back and show the first lines
csv_path = written["hypothesis_1_table.csv"]
print()
print("csv content:")
with open(csv_path, "r", encoding="utf-8") as handle:
    for line in handle:
        print("   ", line.rstrip())

# read the manifest back
print()
print("manifest content:")
with open(manifest_path, "r", encoding="utf-8") as handle:
    loaded = json.load(handle)
for key in sorted(loaded.keys()):
    print("   ", key, "=", loaded[key])

# clean up the temp folder, nothing here is meant to stay
shutil.rmtree(output_directory)
