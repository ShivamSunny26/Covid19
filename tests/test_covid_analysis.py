import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.covid_analysis import load_data, build_analysis, run_analysis


class CovidAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "date": ["2020-01-01", "2020-01-02", "2020-01-01", "2020-01-03"],
            "country": ["A", "A", "B", "B"],
            "new_cases": [1, 2, 3, -1],
            "new_deaths": [0, 1, 0, 0],
            "total_cases": [1, 3, 3, 2],
            "total_deaths": [0, 1, 0, 0],
        })

    def test_latest_country_observation_not_global_max(self):
        result = build_analysis(self.frame)
        row = result["country_summary"].set_index("country").loc["B"]
        self.assertEqual(row["latest_reported_total_cases"], 2)
        self.assertEqual(str(row["latest_report_date"].date()), "2020-01-03")

    def test_negative_daily_revision_is_preserved(self):
        result = build_analysis(self.frame)
        self.assertEqual(result["data_quality"].set_index("check").loc[
            "negative_daily_case_reports", "value"], 1)
        daily = result["daily_reported"].set_index("date")
        self.assertEqual(daily.loc[pd.Timestamp("2020-01-03"), "reported_new_cases"], -1)

    def test_reporting_coverage_is_explicit(self):
        result = build_analysis(self.frame)
        daily = result["daily_reported"].set_index("date")
        self.assertEqual(daily.loc[pd.Timestamp("2020-01-02"), "countries_reporting"], 1)
        self.assertEqual(daily.loc[pd.Timestamp("2020-01-02"), "reporting_coverage_pct"], 50)

    def test_duplicate_country_date_is_rejected(self):
        duplicate = pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "duplicate.csv"
            duplicate.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Duplicate country/date"):
                load_data(path)

    def test_missing_dates_are_not_filled_as_zero(self):
        result = build_analysis(self.frame)
        daily = result["daily_reported"].set_index("date")
        self.assertTrue(pd.isna(daily.loc[pd.Timestamp("2020-01-02"), "reported_new_deaths"])
                        is False)  # A has a report on this date.
        self.assertEqual(len(result["reporting_gaps"]), 1)

    def test_full_pipeline_writes_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            csv = root / "input.csv"
            self.frame.to_csv(csv, index=False)
            run_analysis(csv, root / "out")
            self.assertTrue((root / "out/processed/country_summary.csv").exists())
            self.assertTrue((root / "out/figures/reporting_coverage.png").exists())


if __name__ == "__main__":
    unittest.main()
