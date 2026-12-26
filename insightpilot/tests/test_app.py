import os
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
CLEAN_ENV = {"DEEPSEEK_API_KEY": "", "DEEPSEEK_MODEL": "", "DEEPSEEK_BASE_URL": ""}


class AppSmokeTest(unittest.TestCase):
    """Runs the real Streamlit app headlessly (no browser, no network)."""

    def fresh_app(self) -> AppTest:
        with mock.patch.dict(os.environ, CLEAN_ENV):
            app = AppTest.from_file(APP, default_timeout=60)
            app.run()
        return app

    def test_demo_dataset_renders_in_local_mode(self):
        app = self.fresh_app()
        self.assertFalse(app.exception, [str(e) for e in app.exception])
        self.assertEqual(app.metric[0].value, "242")  # rows
        self.assertEqual(app.metric[1].value, "11")  # columns
        self.assertTrue(any("InsightPilot" in block.value for block in app.markdown))

    def test_generate_button_disabled_without_key(self):
        app = self.fresh_app()
        generate = next(button for button in app.button if button.label == "Generate with DeepSeek")
        self.assertTrue(generate.disabled)

    def test_switching_dataset_recomputes_metrics(self):
        app = self.fresh_app()
        app.sidebar.radio[0].set_value("Student performance (demo)").run()
        self.assertFalse(app.exception, [str(e) for e in app.exception])
        self.assertEqual(app.metric[0].value, "150")
        self.assertEqual(app.metric[1].value, "7")

    def test_chat_answers_locally_without_api_key(self):
        app = self.fresh_app()
        app.chat_input[0].set_value("What is the average revenue?").run()
        self.assertFalse(app.exception, [str(e) for e in app.exception])
        history = app.session_state["chat_history"]
        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[-1]["role"], "assistant")
        self.assertIn("revenue", history[-1]["content"])
        self.assertIn("mean", history[-1]["content"])

    def test_rule_based_highlights_render(self):
        app = self.fresh_app()
        self.assertFalse(app.exception, [str(e) for e in app.exception])
        self.assertTrue(any("Duplicate rows detected" in block.value for block in app.markdown))
        self.assertTrue(any("Rule-based highlights" in expander.label for expander in app.expander))


if __name__ == "__main__":
    unittest.main()
