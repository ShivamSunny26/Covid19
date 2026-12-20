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

    def _write_csv(self, frame, directory):
        path = Path(directory) / "input.csv"
        frame.to_csv(path, index=False)
        return path

    def test_latest_country_observation_not_global_max(self):
        result = build_analysis(self.frame)
        row = result["country_summary"].set_index("country").loc["B"]
        self.assertEqual(row["latest_reported_total_cases"], 2)
        self.assertEqual(str(row["latest_report_date"].date()), "2020-01-03")

    def test_negative_daily_revision_is_preserved(self):
        result = build_analysis(self.frame)
        quality = result["data_quality"].set_index("check")
        self.assertEqual(quality.loc["negative_daily_case_reports", "value"], 1)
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
            path = self._write_csv(duplicate, temp)
            with self.assertRaisesRegex(ValueError, "Duplicate country/date"):
                load_data(path)

    def test_missing_calendar_day_stays_missing(self):
        sparse = self.frame[self.frame["country"].eq("B")].copy()
        result = build_analysis(sparse)
        daily = result["daily_reported"].set_index("date")
        self.assertTrue(pd.isna(daily.loc[pd.Timestamp("2020-01-02"), "reported_new_cases"]))
        self.assertEqual(len(result["reporting_gaps"]), 1)

    def test_invalid_date_is_rejected(self):
        invalid = self.frame.copy()
        invalid.loc[0, "date"] = "not-a-date"
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "invalid or missing date"):
                load_data(self._write_csv(invalid, temp))

    def test_negative_cumulative_total_is_rejected(self):
        invalid = self.frame.copy()
        invalid.loc[0, "total_cases"] = -1
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "Cumulative column"):
                load_data(self._write_csv(invalid, temp))

    def test_missing_numeric_value_is_rejected(self):
        invalid = self.frame.copy()
        invalid.loc[0, "new_cases"] = None
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "missing/non-numeric"):
                load_data(self._write_csv(invalid, temp))

    def test_infinite_numeric_value_is_rejected(self):
        invalid = self.frame.copy()
        invalid.loc[0, "new_cases"] = float("inf")
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "non-finite"):
                load_data(self._write_csv(invalid, temp))

    def test_empty_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "empty.csv"
            self.frame.iloc[0:0].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "no records"):
                load_data(path)

    def test_empty_analysis_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty dataset"):
            build_analysis(self.frame.iloc[0:0])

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


    def test_weekly_totals_and_peak_dates(self):
        result = build_analysis(self.frame)
        weekly = result["weekly_reported"]
        self.assertEqual(int(weekly["reported_new_cases"].sum()), 5)
        peaks = result["peak_analysis"].set_index("country")
        self.assertEqual(peaks.loc["A", "peak_reported_cases"], 2)
        self.assertEqual(str(peaks.loc["A", "peak_cases_date"].date()), "2020-01-02")

    def test_growth_handles_zero_baseline_without_infinity(self):
        frame = self.frame.copy()
        frame.loc[0, "new_cases"] = 0
        result = build_analysis(frame)
        growth = result["growth_analysis"]
        self.assertFalse(growth["cases_growth_pct"].isin([float("inf"), float("-inf")]).any())

    def test_pipeline_writes_new_analysis_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            csv = root / "input.csv"
            self.frame.to_csv(csv, index=False)
            run_analysis(csv, root / "out")
            processed = root / "out/processed"
            self.assertTrue((processed / "weekly_reported.csv").exists())
            self.assertTrue((processed / "peak_analysis.csv").exists())
            self.assertTrue((processed / "key_insights.md").exists())
            self.assertTrue((root / "out/figures/weekly_trends.png").exists())
