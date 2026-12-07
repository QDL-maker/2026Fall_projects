# test 18 - the full pipeline through the runner
# run it with:  python test_18_runner.py
# runs every analysis stage on the real data with small settings and
# prints the files it wrote

import os
import shutil
import sys
import tempfile

# make sure python can find the air_quality_analysis package
base_directory = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_directory)

from air_quality_analysis.analysis_runner import run_full_analysis

csv_path = os.path.join(base_directory, "data", "AirQualityUCI.csv")
output_directory = tempfile.mkdtemp()

written = run_full_analysis(
    csv_path,
    output_directory,
    repetitions=2,
    seed=597,
    maximum_lag=24,
    gap_lengths=[1, 12],
    masked_fraction=0.05,
)

print("=== files written by the runner ===")
file_names = sorted(written.keys())
for file_name in file_names:
    print("   ", file_name)

# peek at the main hypothesis table
print()
print("first two lines of the hypothesis 1 table:")
hypothesis_path = written["hypothesis_1_humidity_interaction.csv"]
with open(hypothesis_path, "r", encoding="utf-8") as handle:
    line_count = 0
    for line in handle:
        if line_count >= 2:
            break
        print("   ", line.rstrip())
        line_count = line_count + 1

# clean up, this run is only a demo
shutil.rmtree(output_directory)
print()
print("temp output removed:", not os.path.isdir(output_directory))
