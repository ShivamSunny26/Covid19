# COVID-19 Global Data Analysis

An exploratory data analysis project examining early COVID-19 reporting trends across countries using Python, Pandas and visualizations.

The analysis focuses on the initial phase of the pandemic covered by the repository's dataset (through March 2020). It is a historical data exercise, not a current public-health dashboard.

## Analysis objectives

- Explore reported cases and deaths over time.
- Compare early reporting trends across countries.
- Calculate daily changes in reported case totals.
- Examine reported case-fatality ratios.
- Use logarithmic charts to compare series with different scales.

## Key concepts

**Daily growth rate**

`daily_growth_pct = (current_cumulative_cases - previous_cumulative_cases) / previous_cumulative_cases × 100`

**Reported case-fatality ratio**

`reported_CFR_pct = cumulative_reported_deaths / cumulative_reported_cases × 100`

These are descriptive calculations based on reported data. They should not be interpreted as infection fatality rates or as causal measures of healthcare-system performance.

## Data and methodology

The project uses a historical COVID-19 dataset covering multiple countries. The analysis pipeline includes:

1. Inspecting column types, missing values and reporting inconsistencies.
2. Cleaning date fields and normalizing numeric columns.
3. Handling corrections in cumulative case counts.
4. Deriving daily changes and descriptive ratios.
5. Aggregating country-level and global time series.
6. Creating charts for trends and country comparisons.

Reporting practices changed over time and differed by country. Early-pandemic data is incomplete and subject to revisions, so visual patterns should be interpreted cautiously.

## Project structure

```text
.
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── covid.ipynb
├── outputs/
│   └── figures/
├── README.md
└── LICENSE
```

The notebook resolves paths relative to the repository root.

## Technology

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib / Seaborn

## Run locally

```bash
python -m venv .venv
```

Activate the environment and install the notebook dependencies used by the project:

```bash
pip install pandas numpy matplotlib seaborn jupyter
jupyter notebook notebooks/covid.ipynb
```

If the notebook uses additional packages, install those in the same environment before running it.

## Limitations

- The dataset covers an early historical reporting window, not the entire pandemic.
- Confirmed cases and reported deaths depend on testing, definitions and reporting practices.
- Missing data and retrospective corrections can affect calculated daily changes.
- Country comparisons are descriptive and do not establish causation.
- The analysis is not medical advice and should not be used for current risk decisions.

## Author

**Shivam Kumar** · [GitHub](https://github.com/ShivamSunny26)
