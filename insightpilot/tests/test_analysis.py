import json
import unittest

import numpy as np
import pandas as pd

from core import analysis


def make_sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = 40
    hours = rng.uniform(1, 10, rows).round(1)
    score = (40 + 5 * hours + rng.normal(0, 3, rows)).round(1).clip(0, 100)
    df = pd.DataFrame(
        {
            "student_id": [f"S{i:03d}" for i in range(rows)],
            "subject": ["Math"] * 24 + ["Science"] * 10 + ["Arts"] * 6,
            "study_hours": hours,
            "final_score": score,
            "city": (["Delhi", "Pune", "Mumbai", "Chennai"] * 10),
            "absences": rng.integers(0, 8, rows).astype(float),
            "enrol_date": pd.date_range("2026-01-01", periods=rows, freq="D").strftime("%Y-%m-%d"),
        }
    )
    df.loc[::9, "city"] = None  # ~11% missing
    df.loc[0, "absences"] = 500.0  # obvious outlier (kept out of study_hours so r stays strong)
    df = pd.concat([df, df.iloc[[1]]], ignore_index=True)  # one duplicate row
    return df


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.df = make_sample_df()
        self.profile = analysis.profile_dataframe(self.df)

    def test_shape_missing_and_duplicates(self):
        p = self.profile
        self.assertEqual(p["n_rows"], 41)
        self.assertEqual(p["n_cols"], 7)
        self.assertGreater(p["n_missing"], 0)
        self.assertEqual(p["n_duplicates"], 1)

    def test_column_kinds(self):
        kinds = {c["name"]: c["kind"] for c in self.profile["columns"]}
        self.assertEqual(kinds["study_hours"], "numeric")
        self.assertEqual(kinds["subject"], "categorical")
        self.assertEqual(kinds["enrol_date"], "datetime")
        self.assertEqual(kinds["student_id"], "text")

    def test_correlation_detects_relationship(self):
        r = self.profile["corr_matrix"]["study_hours"]["final_score"]
        self.assertIsNotNone(r)
        self.assertGreater(r, 0.7)

    def test_outlier_detected(self):
        self.assertGreaterEqual(self.profile["outliers"]["absences"]["count"], 1)

    def test_quality_score_range(self):
        self.assertGreaterEqual(self.profile["quality_score"], 0)
        self.assertLessEqual(self.profile["quality_score"], 100)

    def test_profile_is_json_serializable(self):
        json.dumps(self.profile)  # raises TypeError on numpy scalars

    def test_rule_based_insights_cover_missing_and_duplicates(self):
        titles = " ".join(item["title"].lower() for item in analysis.rule_based_insights(self.profile))
        self.assertIn("missing", titles)
        self.assertIn("duplicate", titles)

    def test_compact_context_includes_columns_and_respects_budget(self):
        ctx = analysis.compact_context(self.df, self.profile)
        self.assertIn("study_hours", ctx)
        self.assertLessEqual(len(ctx), 7100)

    def test_local_answer_numeric_column(self):
        answer = analysis.local_answer(self.df, self.profile, "What is the average study_hours?")
        self.assertIn("study_hours", answer)
        self.assertIn("mean", answer)

    def test_local_answer_missing_values(self):
        answer = analysis.local_answer(self.df, self.profile, "Which columns have missing values?")
        self.assertIn("city", answer)

    def test_suggested_questions_are_non_empty(self):
        questions = analysis.suggested_questions(self.profile)
        self.assertGreaterEqual(len(questions), 3)
        self.assertTrue(all(isinstance(q, str) and q for q in questions))


class LoadCsvTests(unittest.TestCase):
    def test_loads_utf8_with_bom_and_latin1_accents(self):
        bom = "\ufeffname,city\nAna,São Paulo\n".encode("utf-8")
        frame = analysis.load_csv(bom)
        self.assertEqual(list(frame.columns), ["name", "city"])
        latin = "name,city\nAna,S\xe3o Paulo\n".encode("latin-1")
        frame = analysis.load_csv(latin)
        self.assertEqual(frame.loc[0, "city"], "São Paulo")

    def test_empty_columns_profile_does_not_crash(self):
        frame = pd.DataFrame({"a": [], "b": []})
        profile = analysis.profile_dataframe(frame)
        self.assertEqual(profile["n_rows"], 0)


if __name__ == "__main__":
    unittest.main()
