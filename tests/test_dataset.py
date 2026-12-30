"""Dependency-free data integrity tests for the Yes Bank OHLC dataset."""

import csv
from datetime import datetime
from pathlib import Path
import unittest

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "data_YesBank_StockPrices.csv"


def load_rows():
    with DATA_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class TestYesBankDataset(unittest.TestCase):
    def setUp(self):
        self.rows = load_rows()

    def test_schema_and_row_count(self):
        self.assertTrue(DATA_PATH.exists(), f"Missing dataset file: {DATA_PATH}")
        self.assertEqual(len(self.rows), 185)
        self.assertEqual(list(self.rows[0].keys()), ["Date", "Open", "High", "Low", "Close"])

    def test_no_missing_or_duplicate_dates(self):
        dates = []
        for row in self.rows:
            for col in ("Date", "Open", "High", "Low", "Close"):
                self.assertTrue(row[col].strip(), f"Empty value in column {col} for row {row}")
            dates.append(datetime.strptime(row["Date"].strip(), "%b-%y"))
        self.assertEqual(len(dates), len(set(dates)), "Duplicate monthly dates detected")
        self.assertEqual(dates, sorted(dates), "Dates must be sorted chronologically")
        self.assertEqual(self.rows[0]["Date"], "Jul-05")
        self.assertEqual(self.rows[-1]["Date"], "Nov-20")

    def test_ohlc_price_bounds(self):
        for row in self.rows:
            open_p = float(row["Open"])
            high_p = float(row["High"])
            low_p = float(row["Low"])
            close_p = float(row["Close"])
            self.assertGreater(low_p, 0, f"Non-positive Low on {row['Date']}")
            self.assertLessEqual(low_p, open_p, f"Low > Open on {row['Date']}")
            self.assertLessEqual(open_p, high_p, f"Open > High on {row['Date']}")
            self.assertLessEqual(low_p, close_p, f"Low > Close on {row['Date']}")
            self.assertLessEqual(close_p, high_p, f"Close > High on {row['Date']}")


if __name__ == "__main__":
    unittest.main()
