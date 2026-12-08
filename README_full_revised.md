# Humidity, Sensor Response, and Missing-Value Imputation in the UCI Air Quality Data

## About this project

I started this project by looking at an exploratory analysis of the UCI Air Quality dataset. The notebook contains many visualizations, but I wanted to move beyond general EDA and ask questions that could be tested directly.

One issue stood out to me. A PT08 sensor response is not the same as the true concentration of a pollutant, and the response may also depend on environmental conditions. That led me to ask whether relative humidity changes the way a sensor responds to its matching reference measurement.

I was also concerned about the notebook's missing-value treatment. It replaces missing observations with a mean from the same date and then uses forward fill for values that remain missing. Instead of assuming this is harmless, I decided to measure what it does to the analysis.

The project has two related questions:

1. After accounting for reference concentration, temperature, and time patterns, does relative humidity change the relationship between a PT08 sensor response and its matching reference measurement?
2. Can the original notebook's missing-value procedure change that estimated relationship or hide short-term peaks?

I am not trying to build a pollution-prediction model. My focus is sensor behavior and the consequences of a data-cleaning decision.

## Where to begin

This README describes the questions, analysis, results, and limitations. To reproduce everything at once, use [`run_analysis.py`](run_analysis.py). The reusable functions are in [`air_quality_analysis/`](air_quality_analysis/).

I also kept a set of numbered scripts, from `test_01_...py` through `test_19_...py`. They break the analysis into smaller stages and helped me inspect what each part was doing. Formal automated tests are in [`tests/`](tests/). A normal full run writes its tables and settings to `analysis_results/`.

## Data

The data come from the [UCI Air Quality dataset](https://archive.ics.uci.edu/dataset/360/air+quality). There are 9,357 hourly rows from an Italian city, beginning on March 10, 2004, and ending on April 4, 2005.

The file contains five PT08 metal-oxide sensor responses, pollutant measurements from reference analyzers, temperature (`T`), relative humidity (`RH`), and absolute humidity (`AH`). In the official files, `-200` means that the measurement is missing. My loading code converts those values to `NaN` before any model is fitted.

I used the following sensor/reference pairs:

| Sensor response | Reference measurement |
|---|---|
| `PT08.S1(CO)` | `CO(GT)` |
| `PT08.S3(NOx)` | `NOx(GT)` |
| `PT08.S4(NO2)` | `NO2(GT)` |

The distinction between the two columns matters. A PT08 column is a sensor response, while a `GT` column is the corresponding reference-analyzer measurement. The pollutant name in a PT08 column is its nominal target, not a claim that the device responds only to that pollutant.

The analysis I am revisiting is the Kaggle notebook [Air Quality EDA](https://www.kaggle.com/code/prateekmaj21/air-quality-eda). The UCI data are associated with De Vito et al., [*On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario*](https://doi.org/10.1016/j.snb.2007.09.060).

## What I wanted to improve

The original notebook is useful for getting an initial view of the data, but it does not formally test the interaction that became my first question. It also fills missing data without showing how far the filled values may be from the unknown measurements or whether the filling changes a statistical conclusion.

This is especially important for time-series data. A forward-filled value is simply the previous observed value; it is not evidence that the true measurement stayed constant. Long gaps and missing short-term peaks are two situations where that assumption can be misleading.

## Question 1: does humidity modify the sensor/reference relationship?

For each pair, I model the standardized PT08 response as the outcome. The predictors include standardized reference concentration, relative humidity, temperature, a linear elapsed-time trend, and indicator variables for hour of day, day of week, and month.

I included squared terms for the reference measurement and temperature. Those terms allow some curvature in the relationships instead of forcing every effect to be a straight line.

The part of the model that directly answers the question is:

```text
standardized reference measurement × standardized relative humidity
```

This interaction coefficient describes whether the reference-measurement slope changes as humidity changes. Standardizing the continuous variables also makes it possible to report that slope at average humidity, one standard deviation below average, and one standard deviation above average.

The main analysis uses complete cases. In other words, I do not fill missing values before fitting this model. Hour, weekday, and month indicators help account for recurring calendar patterns, although they are not direct measurements of traffic or weather.

Because the records are hourly, nearby residuals may be correlated. I therefore use Newey-West/HAC standard errors. Three sensor/reference interactions are tested together, so I apply the Benjamini-Hochberg procedure to the three p-values.

### Main results

The main run uses a HAC lag of 24.

| Pair | Interaction estimate | 95% confidence interval | BH-adjusted p-value |
|---|---:|---:|---:|
| S1-CO | 0.0177 | [-0.0045, 0.0400] | 0.1178 |
| S3-NOx | 0.0527 | [0.0142, 0.0913] | 0.0110 |
| S4-NO2 | 0.0437 | [0.0131, 0.0742] | 0.0110 |

The S1-CO interval includes zero, so I do not have enough evidence of humidity modification for that pair. S3-NOx and S4-NO2 have positive interaction estimates with intervals that do not include zero under the main HAC setting.

I interpret this as partial support for the first hypothesis. The estimated pattern is not shared by every sensor. S3-NOx and S4-NO2 provide preliminary evidence, while S1-CO does not.

I also reran the uncertainty calculation with HAC lags of 48 and 168. S3 and S4 remain below 0.05 after BH adjustment at lag 48, but neither remains below 0.05 at lag 168. That result makes the conclusion less robust than the lag-24 table alone would suggest. For this reason, I use the word “preliminary” and do not present the interaction as a settled causal effect.

## Question 2: what happens after the notebook's filling method is used?

I reproduced the notebook's filling order so that I could evaluate it. The code first replaces a missing entry with the mean for that column on the same date. If an entry is still missing, the code fills it from the previous chronological observation.

This reproduction is part of the experiment. It is not my recommended way to recover unknown measurements.

I used three different experiments because each one answers a slightly different part of the question.

### Missing-pattern simulation

In the first experiment, I begin with rows where the needed values are known. I then hide some of those values artificially, using patterns based on the missingness found in the dataset. Since I kept the original values, I can measure imputation error and compare the interaction coefficient before and after filling.

The summary is:

| Pair | Baseline interaction | Mean interaction after filling | Mean absolute change |
|---|---:|---:|---:|
| S1-CO | 0.0177 | -0.0106 | 0.0311 |
| S3-NOx | 0.0527 | 0.0616 | 0.0204 |
| S4-NO2 | 0.0437 | 0.0268 | 0.0193 |

The most noticeable example is S1-CO. Its average filled-data estimate changes sign, from `0.0177` to `-0.0106`. These numbers do not prove that every real missing observation would have the same effect. They show that this filling rule is capable of changing the estimate when known observations are hidden and reconstructed.

### Controlled gap lengths

For the second experiment, I create gaps of 1, 3, 6, 12, and 24 consecutive hourly timestamps while keeping the approximate masked fraction similar. I then apply the same filling method and compare reconstruction error, interaction-coefficient change, and short-term variation.

The results are not monotonic for every statistic. A one-hour gap, for example, can sometimes create an abrupt difference rather than smooth it. Across the longer gaps, however, reconstruction error becomes more important, and the short-term variation ratios generally move below one. I therefore do not summarize the method by saying that it always smooths everything. Its effect depends on the length and location of the gap.

### Peak stress test

The final experiment deliberately chooses known sensor peaks, hides them, and fills the missing points. I compare each original peak and filled value with a local rolling-median baseline.

For each sensor, all 25 selected peaks were lower after filling. The median loss of the part of the peak above the local baseline was approximately:

- 100% for S1;
- 93% for S3;
- 99% for S4.

This is a stress test, not an estimate of how often real missing observations occur at peaks. Its purpose is narrower: if a short-term peak is missing, the notebook's procedure can remove most or all of the feature that made it a peak.

Taken together, the experiments support a careful version of the second hypothesis. Daily-mean filling followed by forward fill can change the interaction estimate and can badly distort a missing short-term peak. A value created by this procedure should not be treated as known truth.

## How to run the analysis

The code uses Python, NumPy, pandas, and openpyxl. Install those packages with:

```bash
python -m pip install numpy pandas openpyxl
```

From the repository root, run:

```bash
python run_analysis.py \
  --data data/AirQualityUCI.csv \
  --output analysis_results
```

The defaults are 100 repetitions, random seed 597, HAC lag 24, controlled gaps of 1, 3, 6, 12, and 24 hours, and an approximately 5% masked fraction in the controlled-gap experiment.

Other options are listed by:

```bash
python run_analysis.py --help
```

Automated tests can be run with:

```bash
python -m unittest discover -s tests -v
```

At the time of this README update, all 67 automated tests pass. This includes an end-to-end test using the official dataset.

## Files produced by a full run

The program writes nine CSV tables and one JSON manifest:

| File | What it contains |
|---|---|
| `hypothesis_1_humidity_interaction.csv` | Main interaction results for the three pairs |
| `hypothesis_1_hac_sensitivity.csv` | Interaction inference under HAC lags 24, 48, and 168 |
| `hypothesis_2_imputation_summary.csv` | Summary of the missing-pattern simulation |
| `imputation_simulation_details.csv` | One row for each simulation repetition |
| `hypothesis_2_gap_length_summary.csv` | Results summarized by controlled gap length |
| `gap_length_simulation_details.csv` | Results from individual gap simulations |
| `hypothesis_2_peak_summary.csv` | Summary of the peak stress test |
| `peak_masking_details.csv` | Individual masked-peak results |
| `data_quality_summary.csv` | Missing counts, percentages, and longest missing runs |
| `analysis_manifest.json` | Data range, random seed, and analysis settings |

## Repository layout

```text
2026Fall_projects/
├── air_quality_analysis/       reusable analysis modules
├── data/                       official UCI data files
├── tests/                      automated tests
├── run_analysis.py             command-line entry point
├── test_01_...py               smaller step-by-step demonstrations
└── README.md                    project explanation and results
```

## Limitations and current status

This is an observational analysis. A nonzero interaction is evidence that the estimated relationship changes with humidity; by itself, it does not prove that humidity physically caused the change.

The complete-case model can still be biased if the probability of missingness depends on conditions that are not observed. The calendar indicators account for recurring hour, weekday, and month patterns, but the dataset does not give me direct measures of traffic, holidays, wind, or precipitation.

The records cover one site and roughly one year. I therefore cannot assume that the same pattern applies to every PT08 device or location. The HAC sensitivity results also show that the strength of the statistical evidence depends on the autocorrelation window.

Finally, the peak experiment is intentionally a difficult case. It tells me what the filling method does when a peak is missing, not how frequently real missingness occurs at peaks.

There are still parts of the implementation and presentation that I am reviewing. If I find a remaining problem, I will identify it rather than treating the current code as error-free.

## AI use disclosure

I used ChatGPT as an auxiliary tool during several stages of this project. In the research-design stage, AI helped me revise the hypotheses in response to instructor feedback and reformulate the first question as a reference-measurement-by-humidity interaction. It also helped me plan the missing-data experiments for the second question.

For the implementation, AI provided substantial ideas for the interaction design matrix, HAC standard errors, the Benjamini-Hochberg correction, and the missing-data experiments. Artificially simulating missing observations, comparing different gap lengths, and carrying out a peak-masking stress test were new topics for me, and AI gave me useful starting points. AI also suggested automated test cases, explained Python code that I did not understand, and helped edit and polish this README.

All numerical results in this repository were produced by running the repository code on the UCI Air Quality dataset. AI was not used as an empirical-data source or as a scientific citation. The dataset, original notebook, and related publication are cited separately. I am continuing to review the implementation so that I can explain the methods, results, and limitations accurately.
