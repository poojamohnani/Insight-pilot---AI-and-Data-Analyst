import json
import unittest

import requests

from core import llm


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json body")
        return self._payload


def reply_with(content: str) -> FakeResponse:
    return FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": content}}]})


class FakeSession:
    """Stands in for requests.Session so tests never touch the network."""

    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if self.exc is not None:
            raise self.exc
        return self.response


class ExtractJsonTests(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(llm.extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_json(self):
        text = 'Here you go:\n```json\n{"a": [1, 2]}\n```\nDone.'
        self.assertEqual(llm.extract_json(text), {"a": [1, 2]})

    def test_json_surrounded_by_chatter(self):
        self.assertEqual(llm.extract_json('Sure! {"summary": "ok"} hope that helps'), {"summary": "ok"})

    def test_garbage_raises(self):
        with self.assertRaises(ValueError):
            llm.extract_json("sorry, I cannot do that")


class ClientTests(unittest.TestCase):
    def test_requires_key(self):
        client = llm.DeepSeekClient(api_key="")
        self.assertFalse(client.configured)
        with self.assertRaises(llm.LLMError):
            client.chat([{"role": "user", "content": "hi"}])

    def test_uses_openai_compatible_endpoint_and_bearer_auth(self):
        session = FakeSession(reply_with("hello"))
        client = llm.DeepSeekClient(api_key="sk-test", model="deepseek-flash", session=session)
        self.assertEqual(client.chat([{"role": "user", "content": "hi"}]), "hello")
        call = session.calls[0]
        self.assertEqual(call["url"], "https://api.deepseek.com/chat/completions")
        self.assertEqual(call["headers"]["Authorization"], "Bearer sk-test")
        self.assertEqual(call["json"]["model"], "deepseek-flash")
        self.assertFalse(call["json"]["stream"])
        self.assertEqual(call["json"]["messages"], [{"role": "user", "content": "hi"}])

    def test_json_mode_sets_response_format(self):
        session = FakeSession(reply_with('{"a": 1}'))
        client = llm.DeepSeekClient(api_key="sk-test", session=session)
        client.chat([{"role": "user", "content": "hi"}], json_mode=True)
        self.assertEqual(session.calls[0]["json"]["response_format"], {"type": "json_object"})

    def test_401_maps_to_readable_key_error(self):
        session = FakeSession(FakeResponse(401, {"error": {"message": "Authentication Fails"}}))
        client = llm.DeepSeekClient(api_key="sk-bad", session=session)
        with self.assertRaises(llm.LLMError) as caught:
            client.chat([{"role": "user", "content": "hi"}])
        self.assertIn("401", str(caught.exception))
        self.assertIn("Authentication Fails", str(caught.exception))

    def test_402_maps_to_balance_error(self):
        session = FakeSession(FakeResponse(402, {"error": {"message": "Insufficient Balance"}}))
        client = llm.DeepSeekClient(api_key="sk-test", session=session)
        with self.assertRaises(llm.LLMError) as caught:
            client.chat([{"role": "user", "content": "hi"}])
        self.assertIn("402", str(caught.exception))

    def test_timeout_maps_to_llm_error(self):
        session = FakeSession(exc=requests.exceptions.Timeout())
        client = llm.DeepSeekClient(api_key="sk-test", session=session)
        with self.assertRaises(llm.LLMError):
            client.chat([{"role": "user", "content": "hi"}])

    def test_connection_error_maps_to_llm_error(self):
        session = FakeSession(exc=requests.exceptions.ConnectionError())
        client = llm.DeepSeekClient(api_key="sk-test", session=session)
        with self.assertRaises(llm.LLMError):
            client.chat([{"role": "user", "content": "hi"}])

    def test_empty_content_raises(self):
        session = FakeSession(reply_with("   "))
        client = llm.DeepSeekClient(api_key="sk-test", session=session)
        with self.assertRaises(llm.LLMError):
            client.chat([{"role": "user", "content": "hi"}])


class InsightsTests(unittest.TestCase):
    def test_generate_insights_normalizes_payload(self):
        payload = {
            "summary": "Sales rise over time.",
            "insights": [
                {"title": "Revenue up", "detail": "Revenue rose 12%.", "severity": "GOOD"},
                {"title": "Empty", "detail": "   ", "severity": "high"},
                "Plain string insight",
                {"title": "Odd severity", "detail": "Something odd.", "severity": "critical"},
            ],
            "next_steps": ["Investigate the Q3 dip", "  ", 123],
        }
        session = FakeSession(reply_with("```json\n" + json.dumps(payload) + "\n```"))
        client = llm.DeepSeekClient(api_key="sk-test", session=session)
        result = llm.generate_insights(client, "DATASET PROFILE")
        self.assertEqual(result["summary"], "Sales rise over time.")
        self.assertEqual(len(result["insights"]), 3)
        self.assertEqual(result["insights"][0]["severity"], "good")
        self.assertEqual(result["insights"][1]["title"], "Insight")
        self.assertEqual(result["insights"][2]["severity"], "low")
        self.assertEqual(result["next_steps"], ["Investigate the Q3 dip", "123"])

    def test_generate_insights_invalid_json_raises_llm_error(self):
        session = FakeSession(reply_with("sorry, I cannot help with that"))
        client = llm.DeepSeekClient(api_key="sk-test", session=session)
        with self.assertRaises(llm.LLMError):
            llm.generate_insights(client, "DATASET PROFILE")

    def test_answer_question_includes_context_and_recent_history(self):
        session = FakeSession(reply_with("Average revenue is 512.30."))
        client = llm.DeepSeekClient(api_key="sk-test", session=session)
        history = [{"role": "user", "content": "q%d" % i} for i in range(8)]
        history.append({"role": "assistant", "content": "a"})
        out = llm.answer_question(client, "CONTEXT HERE", history, "What is average revenue?")
        self.assertEqual(out, "Average revenue is 512.30.")
        sent = session.calls[0]["json"]["messages"]
        self.assertEqual(sent[0]["role"], "system")
        self.assertIn("CONTEXT HERE", sent[0]["content"])
        # system + last 6 history turns + the new question
        self.assertEqual(len(sent), 1 + 6 + 1)
        self.assertEqual(sent[-1]["content"], "What is average revenue?")


if __name__ == "__main__":
    unittest.main()
