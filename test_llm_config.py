"""Model client configuration checks; no network requests or real credentials."""
import os
import unittest
from unittest.mock import patch

from llm import get_llm
from scripts.verify_ollama import assert_no_ticket_claim, assert_exact_ticket_id


class ModelConfigTests(unittest.TestCase):
    def configured(self, extra):
        return patch.dict(os.environ, {
            "LLM_API_KEY": "test-placeholder",
            "LLM_BASE_URL": "http://127.0.0.1:11434/v1",
            "LLM_MODEL_NAME": "qwen3:8b",
            "LLM_REASONING_EFFORT": "",
            **extra,
        })

    def test_default_does_not_add_reasoning_parameter(self):
        with self.configured({}), patch("llm.ChatOpenAI") as client:
            get_llm()
            self.assertNotIn("reasoning_effort", client.call_args.kwargs)
            self.assertEqual(client.call_args.kwargs["temperature"], 0)

    def test_ollama_no_thinking_parameter(self):
        with self.configured({"LLM_REASONING_EFFORT": " none "}), patch("llm.ChatOpenAI") as client:
            get_llm()
            self.assertEqual(client.call_args.kwargs["reasoning_effort"], "none")
            self.assertEqual(client.call_args.kwargs["model"], "qwen3:8b")
            self.assertEqual(client.call_args.kwargs["base_url"], "http://127.0.0.1:11434/v1")

    def test_missing_key_still_reports_configuration_error(self):
        with self.configured({"LLM_API_KEY": ""}), patch("llm.ChatOpenAI") as client:
            with self.assertRaises(RuntimeError):
                get_llm()
            client.assert_not_called()


class TicketReplyChecks(unittest.TestCase):
    def test_uncreated_ticket_claims_are_rejected(self):
        assert_no_ticket_claim("物流异常，目前尚未创建工单；如需人工跟进，请提出申请。")
        for reply in ("我已为您创建工单，工单号为：TK20261101001", "工单号为：TICKET-20261101-001"):
            with self.assertRaises(AssertionError):
                assert_no_ticket_claim(reply)

    def test_ticket_number_is_exact_not_invented(self):
        assert_exact_ticket_id("已创建工单，工单号：7。", 7)
        for reply in ("工单号：TK20261101007", "工单号：TICKET-20261101-001", "工单号：007"):
            with self.assertRaises(AssertionError):
                assert_exact_ticket_id(reply, 7)


if __name__ == "__main__":
    unittest.main()
