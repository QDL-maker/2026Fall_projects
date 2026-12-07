# test 19 - end to end run on the official dataset
# run it with:  python test_19_end_to_end.py
# runs the whole pipeline once and checks the main outputs

import json
import os
import shutil
import sys
import tempfile

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

import pandas

from air_quality_analysis.analysis_runner import run_full_analysis

data_path = os.path.join(base_directory, "data", "AirQualityUCI.xlsx")
output_directory = tempfile.mkdtemp()

written = run_full_analysis(
    data_path,
    output_directory,
    repetitions=2,
    seed=597,
    maximum_lag=24,
    gap_lengths=[1, 6],
    masked_fraction=0.05,
)

hypothesis_path = os.path.join(output_directory, "hypothesis_1_humidity_interaction.csv")
hypothesis_frame = pandas.read_csv(hypothesis_path)

manifest_path = os.path.join(output_directory, "analysis_manifest.json")
with open(manifest_path, "r", encoding="utf-8") as handle:
    manifest = json.load(handle)

print("=== end to end run on the official dataset ===")
print("output files:", len(written))
print("hypothesis 1 rows:", len(hypothesis_frame))
print("manifest row count:", manifest["row_count"])
print("manifest seed:", manifest["seed"])
print("manifest hac lags:", manifest["hac_lags"])

print()
print("interaction estimates:")
for row_index in range(len(hypothesis_frame)):
    sensor = hypothesis_frame.loc[row_index, "sensor"]
    beta = float(hypothesis_frame.loc[row_index, "interaction_beta"])
    p_value = float(hypothesis_frame.loc[row_index, "interaction_p_value"])
    print("   ", sensor, "-> beta", round(beta, 5), " p", round(p_value, 4))

# clean up the demo output
shutil.rmtree(output_directory)
