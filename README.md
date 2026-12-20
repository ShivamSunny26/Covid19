# COVID-19 Global Data Analysis

A reproducible exploratory analysis of historical early-pandemic COVID-19 reports using Python, Pandas and Matplotlib.

> **Scope:** The included dataset ends on 28 March 2020. This is a historical data-analysis project, not a current public-health dashboard or a source for present-day risk decisions.

## What this project does

- Validates the raw dataset, rejects empty inputs and non-finite numeric values, and checks country/date keys.
- Preserves negative daily values as reported corrections instead of clipping them to zero.
- Builds country summaries from each country's **latest available observation**, not its historical maximum.
- Aggregates daily reported cases and deaths while exposing the number and percentage of countries reporting.
- Leaves missing reporting days as missing; it does not silently convert them to zero.
- Measures reporting gaps and cumulative-count revisions.
- Produces country summaries, daily and weekly trends, peak dates, daily growth, reporting gaps, automated insights, and six visualizations.
- Runs automated tests and executes the notebook in GitHub Actions.

## Important metric definitions

**Latest country total:** the cumulative total on the most recent date available for that country. Different countries may therefore have different latest report dates.

**Daily reported total:** the sum of daily `new_cases` or `new_deaths` among records present on that date. It is not guaranteed to represent every country. Always inspect `countries_reporting` and `reporting_coverage_pct`.

**Seven-day average:** rolling mean of observed daily reported totals. Missing dates remain missing and prevent a full seven-observation window.

**Reported case-fatality ratio (CFR):** reported cumulative deaths divided by reported cumulative cases, multiplied by 100. This is not an infection-fatality rate and is affected by testing, reporting delays, case definitions and follow-up time.

## Project structure

```text
.
├── data/
│   └── raw/covid.csv
├── notebooks/covid.ipynb
├── src/covid_analysis.py
├── tests/test_covid_analysis.py
├── .github/workflows/covid-validation.yml
├── requirements.txt
└── README.md
```

Generated CSV summaries and figures are created under the selected output directory and uploaded as a CI artifact rather than committed as stale outputs.

## Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.covid_analysis --input data/raw/covid.csv --output data
jupyter notebook notebooks/covid.ipynb
```

Run the notebook from the repository root. It imports the same pipeline used by the tests and command-line workflow.

## Outputs

The pipeline writes `country_summary.csv`, `daily_reported.csv`, `data_quality.csv`, `reporting_gaps.csv`, `weekly_reported.csv`, `growth_analysis.csv`, `peak_analysis.csv`, `key_insights.md`, and `analysis_metadata.json` under `data/processed/`. Figures are written to `data/figures/`, including weekly trends and a top-country case heatmap.

## Limitations and interpretation

- The dataset is an early-pandemic snapshot, not the full COVID-19 timeline.
- Country and regional reporting schedules differ; daily aggregates are explicitly coverage-aware.
- Negative daily reports and decreases in cumulative counts can reflect retrospective corrections. They are retained and flagged, not silently erased.
- Missing records do not mean zero cases or deaths.
- Raw counts are not population-adjusted; the dataset does not include population, age, testing volume, vaccination or healthcare-capacity fields.
- Country comparisons are descriptive and do not establish causation.
- The source dataset's provenance and license should be verified against the original publisher before redistribution.

## License

See [LICENSE](LICENSE).
