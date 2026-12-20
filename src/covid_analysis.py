from __future__ import annotations

from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

REQUIRED_COLUMNS = {
    "date", "country", "new_cases", "new_deaths", "total_cases", "total_deaths"
}
NUMERIC_COLUMNS = ["new_cases", "new_deaths", "total_cases", "total_deaths"]


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate the source without silently changing reported values."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"COVID dataset not found: {path}")

    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("Dataset contains no records")

    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    frame = frame[list(sorted(REQUIRED_COLUMNS))].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        bad = int(frame["date"].isna().sum())
        raise ValueError(f"Found {bad} invalid or missing date values")

    frame["country"] = frame["country"].astype("string").str.strip()
    if frame["country"].isna().any() or frame["country"].eq("").any():
        raise ValueError("Country names must not be blank or missing")

    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ValueError(f"Column {column!r} contains missing/non-numeric values")
        if not pd.Series(pd.notna(frame[column]) & frame[column].map(lambda value: abs(value) != float("inf"))).all():
            raise ValueError(f"Column {column!r} contains non-finite numeric values")
        if (frame[column] < 0).any() and column in ("total_cases", "total_deaths"):
            raise ValueError(f"Cumulative column {column!r} contains negative values")

    duplicate_mask = frame.duplicated(["date", "country"], keep=False)
    if duplicate_mask.any():
        examples = frame.loc[duplicate_mask, ["date", "country"]].head(5)
        raise ValueError(
            "Duplicate country/date records found: "
            + examples.to_string(index=False)
        )

    return frame.sort_values(["country", "date"]).reset_index(drop=True)


def build_analysis(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create country snapshots, reporting-aware daily totals, and QA details."""
    if frame.empty:
        raise ValueError("Cannot analyze an empty dataset")
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Analysis input is missing required columns: {sorted(missing)}")

    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data = data.sort_values(["country", "date"]).reset_index(drop=True)

    # Latest available observation per country; countries may have different last dates.
    latest = data.groupby("country", as_index=False, sort=False).tail(1).copy()
    latest["reported_cfr_pct"] = (
        latest["total_deaths"].div(latest["total_cases"].where(latest["total_cases"].ne(0)))
        .mul(100)
    )
    country_summary = latest[
        ["country", "date", "total_cases", "total_deaths", "reported_cfr_pct"]
    ].rename(columns={
        "date": "latest_report_date",
        "total_cases": "latest_reported_total_cases",
        "total_deaths": "latest_reported_total_deaths",
    }).sort_values("latest_reported_total_cases", ascending=False)

    # These are sums of daily reports received on each date, not a complete global
    # incidence series. Keep reporting coverage visible and never fill missing
    # country reports with zero.
    daily = data.groupby("date").agg(
        reported_new_cases=("new_cases", "sum"),
        reported_new_deaths=("new_deaths", "sum"),
        countries_reporting=("country", "nunique"),
    ).sort_index()
    expected_countries = int(data["country"].nunique())
    calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(calendar)
    daily.index.name = "date"
    daily["countries_reporting"] = daily["countries_reporting"].fillna(0).astype(int)
    daily["reporting_coverage_pct"] = (
        daily["countries_reporting"] / expected_countries * 100
    )
    # Missing date totals stay NaN. Rolling averages require seven observed dates.
    daily["reported_cases_7d_avg"] = daily["reported_new_cases"].rolling(
        window=7, min_periods=7
    ).mean()
    daily["reported_deaths_7d_avg"] = daily["reported_new_deaths"].rolling(
        window=7, min_periods=7
    ).mean()
    daily = daily.reset_index()

    ordered = data.sort_values(["country", "date"]).copy()
    ordered["previous_total_cases"] = ordered.groupby("country")["total_cases"].shift()
    ordered["previous_total_deaths"] = ordered.groupby("country")["total_deaths"].shift()
    ordered["case_revision"] = ordered["total_cases"] - ordered["previous_total_cases"]
    ordered["death_revision"] = ordered["total_deaths"] - ordered["previous_total_deaths"]

    gap_days = ordered.groupby("country")["date"].diff().dt.days
    gap_rows = ordered.loc[gap_days.gt(1), ["country", "date"]].copy()
    gap_rows["days_since_previous_report"] = gap_days[gap_days.gt(1)].astype(int)

    quality = pd.DataFrame([
        {"check": "rows", "value": int(len(data)), "interpretation": "Source records"},
        {"check": "countries", "value": expected_countries, "interpretation": "Distinct country/region labels"},
        {"check": "duplicate_country_date_keys", "value": int(data.duplicated(["country", "date"]).sum()), "interpretation": "Must be zero"},
        {"check": "negative_daily_case_reports", "value": int(data["new_cases"].lt(0).sum()), "interpretation": "Retained as reported revisions"},
        {"check": "negative_daily_death_reports", "value": int(data["new_deaths"].lt(0).sum()), "interpretation": "Retained as reported revisions"},
        {"check": "cumulative_case_decreases", "value": int(ordered["case_revision"].lt(0).sum()), "interpretation": "Retrospective revisions in cumulative totals"},
        {"check": "cumulative_death_decreases", "value": int(ordered["death_revision"].lt(0).sum()), "interpretation": "Retrospective revisions in cumulative totals"},
        {"check": "country_reporting_gaps_over_1_day", "value": int(len(gap_rows)), "interpretation": "Gaps are not assumed to mean zero cases"},
    ])

    # Daily growth by country. A zero previous-day value has undefined percentage growth.
    growth = ordered[["country", "date", "new_cases", "new_deaths"]].copy()
    grouped_growth = growth.groupby("country", sort=False)
    growth["cases_growth_pct"] = grouped_growth["new_cases"].pct_change(fill_method=None).mul(100)
    growth["deaths_growth_pct"] = grouped_growth["new_deaths"].pct_change(fill_method=None).mul(100)
    growth[["cases_growth_pct", "deaths_growth_pct"]] = growth[
        ["cases_growth_pct", "deaths_growth_pct"]
    ].replace([float("inf"), float("-inf")], float("nan"))

    # Weekly reported counts are sums of records actually present in each week.
    weekly_source = data[["date", "country", "new_cases", "new_deaths"]].copy()
    weekly_source["week_start"] = weekly_source["date"] - pd.to_timedelta(
        weekly_source["date"].dt.weekday, unit="D"
    )
    weekly = weekly_source.groupby("week_start").agg(
        reported_new_cases=("new_cases", "sum"),
        reported_new_deaths=("new_deaths", "sum"),
        countries_reporting=("country", "nunique"),
    ).sort_index()
    weekly["reporting_coverage_pct"] = weekly["countries_reporting"] / expected_countries * 100
    weekly = weekly.reset_index()

    # Peak dates are based on the largest single daily report per country.
    peak_rows = []
    for country, group in data.groupby("country", sort=False):
        case_peak = group.loc[group["new_cases"].idxmax()]
        death_peak = group.loc[group["new_deaths"].idxmax()]
        peak_rows.append({
            "country": country,
            "peak_reported_cases": case_peak["new_cases"],
            "peak_cases_date": case_peak["date"],
            "peak_reported_deaths": death_peak["new_deaths"],
            "peak_deaths_date": death_peak["date"],
        })
    peak_analysis = pd.DataFrame(peak_rows).sort_values(
        "peak_reported_cases", ascending=False
    )

    return {
        "country_summary": country_summary.reset_index(drop=True),
        "daily_reported": daily,
        "weekly_reported": weekly,
        "growth_analysis": growth.reset_index(drop=True),
        "peak_analysis": peak_analysis.reset_index(drop=True),
        "data_quality": quality,
        "reporting_gaps": gap_rows.reset_index(drop=True),
        "country_observations": ordered,
    }


def create_figures(results: dict[str, pd.DataFrame], figures_dir: str | Path) -> None:
    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    daily = results["daily_reported"]
    countries = results["country_summary"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily["date"], daily["reported_new_cases"], alpha=.35, label="Reported daily cases")
    ax.plot(daily["date"], daily["reported_cases_7d_avg"], linewidth=2, label="7-day average")
    ax.set(title="Daily COVID-19 cases reported in available country records",
           xlabel="Report date", ylabel="Reported cases")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "reported_daily_cases.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily["date"], daily["reported_new_deaths"], alpha=.35, label="Reported daily deaths")
    ax.plot(daily["date"], daily["reported_deaths_7d_avg"], linewidth=2, label="7-day average")
    ax.set(title="Daily COVID-19 deaths reported in available country records",
           xlabel="Report date", ylabel="Reported deaths")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "reported_daily_deaths.png", dpi=150)
    plt.close(fig)

    top = countries.nlargest(10, "latest_reported_total_cases").sort_values(
        "latest_reported_total_cases"
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["country"], top["latest_reported_total_cases"])
    ax.set(title="Top 10 countries/regions by latest reported cumulative cases",
           xlabel="Latest reported cumulative cases", ylabel="Country/region")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "top_10_countries.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily["date"], daily["reporting_coverage_pct"])
    ax.set(title="Country reporting coverage by date",
           xlabel="Report date", ylabel="Countries reporting (%)", ylim=(0, 105))
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "reporting_coverage.png", dpi=150)
    plt.close(fig)

    weekly = results["weekly_reported"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly["week_start"], weekly["reported_new_cases"], marker="o", label="Reported cases")
    ax.plot(weekly["week_start"], weekly["reported_new_deaths"], marker="o", label="Reported deaths")
    ax.set(title="Weekly reported COVID-19 cases and deaths", xlabel="Week starting", ylabel="Reported count")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "weekly_trends.png", dpi=150)
    plt.close(fig)

    # Heatmap uses the ten countries with the largest latest reported totals.
    top_names = countries.nlargest(10, "latest_reported_total_cases")["country"].tolist()
    observations = results["country_observations"]
    heat = observations[observations["country"].isin(top_names)].pivot(
        index="country", columns="date", values="new_cases"
    )
    if not heat.empty:
        fig, ax = plt.subplots(figsize=(14, 6))
        image = ax.imshow(np.ma.masked_invalid(heat.to_numpy(dtype=float)), aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(heat.index)), labels=heat.index)
        tick_positions = list(range(0, len(heat.columns), max(1, len(heat.columns) // 8)))
        ax.set_xticks(tick_positions, labels=[heat.columns[i].strftime("%Y-%m-%d") for i in tick_positions], rotation=35, ha="right")
        ax.set(title="Daily reported cases: top 10 countries/regions", xlabel="Report date", ylabel="Country/region")
        fig.colorbar(image, ax=ax, label="Reported new cases")
        fig.tight_layout()
        fig.savefig(out / "country_cases_heatmap.png", dpi=150)
        plt.close(fig)


def run_analysis(csv_path: str | Path, output_dir: str | Path) -> dict[str, pd.DataFrame]:
    output = Path(output_dir)
    processed = output / "processed"
    figures = output / "figures"
    processed.mkdir(parents=True, exist_ok=True)

    source = load_data(csv_path)
    results = build_analysis(source)
    for name in (
        "country_summary", "daily_reported", "weekly_reported", "growth_analysis",
        "peak_analysis", "data_quality", "reporting_gaps"
    ):
        results[name].to_csv(processed / f"{name}.csv", index=False)
    create_figures(results, figures)

    daily = results["daily_reported"].dropna(subset=["reported_new_cases"])
    peak_case_day = daily.loc[daily["reported_new_cases"].idxmax()]
    peak_death_day = daily.loc[daily["reported_new_deaths"].idxmax()]
    top_country = results["country_summary"].iloc[0]
    insights = [
        "# Automated COVID-19 analysis insights",
        "",
        "> Historical reported data only. These observations are descriptive, not current health guidance.",
        "",
        f"- Highest daily reported case total in the available records: {peak_case_day['reported_new_cases']:,.0f} on {peak_case_day['date'].date()}.",
        f"- Highest daily reported death total in the available records: {peak_death_day['reported_new_deaths']:,.0f} on {peak_death_day['date'].date()}.",
        f"- Largest latest available country/region total: {top_country['country']} ({top_country['latest_reported_total_cases']:,.0f} cases; latest report {top_country['latest_report_date'].date()}).",
        f"- Countries/regions represented: {int(source['country'].nunique())}.",
        f"- Reporting gaps greater than one day: {len(results['reporting_gaps'])}.",
        "",
        "Daily totals include only reports present for each date. Country reporting coverage and retrospective revisions must be considered when interpreting peaks and growth.",
    ]
    (processed / "key_insights.md").write_text("\n".join(insights) + "\n", encoding="utf-8")

    metadata = {
        "source_file": str(csv_path),
        "rows": int(len(source)),
        "countries": int(source["country"].nunique()),
        "start_date": source["date"].min().date().isoformat(),
        "end_date": source["date"].max().date().isoformat(),
        "methodology": (
            "Country summaries use each country's latest available observation. "
            "Daily totals sum daily reports present on each date and include reporting "
            "coverage; missing country reports are not imputed as zero."
        ),
    }
    (processed / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run validated COVID-19 EDA pipeline")
    parser.add_argument("--input", default="data/raw/covid.csv")
    parser.add_argument("--output", default="data")
    args = parser.parse_args()
    results = run_analysis(args.input, args.output)
    print(results["data_quality"].to_string(index=False))
    print("\nTop 10 countries by latest available reported cases:")
    print(results["country_summary"].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
