import unittest
from pathlib import Path

import pandas as pd

from core import analysis, charts

DATA = Path(__file__).resolve().parents[1] / "data"


class AutoChartsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = analysis.load_csv(str(DATA / "ecommerce_sales.csv"))
        cls.profile = analysis.profile_dataframe(cls.df)

    def test_gallery_built_for_demo_data(self):
        gallery = charts.auto_charts(self.df, self.profile)
        self.assertGreaterEqual(len(gallery), 6)
        for title, figure in gallery:
            self.assertTrue(title)
            self.assertGreater(len(figure.data), 0)

    def test_every_chart_builder_returns_a_figure(self):
        fig = charts.histogram(self.df, "revenue")
        self.assertIn("revenue", fig.layout.title.text)
        fig = charts.category_bar(self.df, "product_category")
        self.assertIn("product_category", fig.layout.title.text)
        fig = charts.correlation_heatmap(self.profile)
        self.assertIn("Correlation", fig.layout.title.text)
        fig = charts.scatter_plot(self.df, "units", "revenue")
        self.assertIn("revenue vs units", fig.layout.title.text)
        fig = charts.box_by_category(self.df, "channel", "revenue")
        self.assertIn("revenue by channel", fig.layout.title.text)
        fig = charts.line_over_time(self.df["order_date"], self.df["revenue"], "revenue")
        self.assertIsNotNone(fig)
        self.assertIn("revenue over time", fig.layout.title.text)

    def test_line_over_time_returns_none_when_dates_unparseable(self):
        dates = pd.Series(["not a date", "also not a date"])
        self.assertIsNone(charts.line_over_time(dates, pd.Series([1.0, 2.0]), "value"))

    def test_histogram_works_with_missing_values(self):
        fig = charts.histogram(self.df, "rating")
        self.assertGreater(len(fig.data), 0)


if __name__ == "__main__":
    unittest.main()
