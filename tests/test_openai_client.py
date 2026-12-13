"""Exercise the real OpenAI SDK with an in-memory HTTP transport."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

from openai_client import ModelAPIError, ModelSession, OpenAIConfig, openai_session


def settings() -> dict:
    return {
        "model": "gpt-5.6-luna", "reasoning_effort": "low",
        "openai": {
            "name": "NarrativeAPI", "api_key": "test-secret",
            "base_url": "https://api.openai.com/v1",
            "timeout_seconds": 120, "max_retries": 2,
        },
    }


def response_payload(text: str = '{"status":"ok"}') -> dict:
    return {
        "id": "resp_test", "object": "response", "created_at": 1,
        "status": "completed", "model": "gpt-5.6-luna",
        "output": [
            {"type": "reasoning", "id": "rs_test", "summary": [],
             "encrypted_content": "opaque-reasoning"},
            {"type": "message", "id": "msg_test", "role": "assistant",
             "status": "completed", "phase": "final_answer", "content": [
                 {"type": "output_text", "text": text, "annotations": []},
             ]},
        ],
    }


class TestOpenAIConfig(unittest.TestCase):
    def load(self, data) -> OpenAIConfig:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return OpenAIConfig.from_json(path)

    def test_local_settings_and_secret_repr(self):
        config = self.load(settings())
        self.assertEqual(config.name, "NarrativeAPI")
        self.assertEqual(config.model, "gpt-5.6-luna")
        self.assertEqual(config.reasoning_effort, "low")
        self.assertEqual(config.api_key, "test-secret")
        self.assertNotIn(config.api_key, repr(config))

    def test_invalid_settings_do_not_echo_values(self):
        for key, value in (
            ("api_key", ""), ("name", None), ("base_url", "http://test-secret"),
            ("timeout_seconds", 0), ("timeout_seconds", True),
            ("timeout_seconds", float("inf")), ("max_retries", -1),
            ("max_retries", True),
        ):
            with self.subTest(key=key, value=value):
                data = settings()
                data["openai"][key] = value
                with self.assertRaises(ValueError) as caught:
                    self.load(data)
                self.assertNotIn("test-secret", str(caught.exception))
        for data in ([], {}, {"openai": []}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.load(data)

    def test_factory_forwards_settings_logs_model_and_closes_client(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(settings()), encoding="utf-8")
            fields = {}
            with patch("openai_client.OpenAI") as factory:
                with openai_session(config_path=path, log_fields=fields,
                                    model_key="judge_model") as session:
                    self.assertIsInstance(session, ModelSession)
                factory.assert_called_once_with(
                    api_key="test-secret", base_url="https://api.openai.com/v1",
                    timeout=120, max_retries=2,
                )
                factory.return_value.__exit__.assert_called_once()
            self.assertEqual(fields, {"judge_model": "gpt-5.6-luna"})


class TestOpenAIRequests(unittest.TestCase):
    def setUp(self):
        self.config = OpenAIConfig("NarrativeAPI", "test-secret", "gpt-5.6-luna", "low")
        self.requests = []

    def client(self, handler, retries=0):
        def record(request):
            self.requests.append(json.loads(request.content))
            self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
            self.assertEqual(request.headers["authorization"], "Bearer test-secret")
            return handler(request)

        client = OpenAI(
            api_key=self.config.api_key, max_retries=retries,
            http_client=httpx.Client(transport=httpx.MockTransport(record)),
        )
        self.addCleanup(client.close)
        return client

    def test_request_and_repair_preserve_full_history(self):
        first = response_payload('{"graph_id":"wrong"}')
        payloads = iter((first, response_payload('{"graph_id":"correct"}')))
        session = ModelSession(self.client(lambda r: httpx.Response(200, json=next(payloads))),
                               self.config)
        self.assertEqual(session.run("Generate JSON graph").final_response,
                         '{"graph_id":"wrong"}')
        self.assertEqual(session.run("Repair graph_id").final_response,
                         '{"graph_id":"correct"}')
        initial, repair = self.requests
        self.assertEqual(initial["model"], "gpt-5.6-luna")
        self.assertEqual(initial["reasoning"], {"effort": "low"})
        self.assertEqual(initial["text"], {"format": {"type": "json_object"}})
        self.assertFalse(initial["store"])
        self.assertEqual(initial["include"], ["reasoning.encrypted_content"])
        self.assertNotIn("tools", initial)
        self.assertEqual(initial["input"], [{"role": "user", "content": "Generate JSON graph"}])
        self.assertEqual(repair["input"], [
            *initial["input"], *first["output"], {"role": "user", "content": "Repair graph_id"},
        ])

    def test_separate_sessions_do_not_share_proposal_history(self):
        client = self.client(lambda r: httpx.Response(200, json=response_payload()))
        ModelSession(client, self.config).run("Proposal JSON")
        ModelSession(client, self.config).run("Judge JSON")
        self.assertEqual(self.requests[1]["input"], [{"role": "user", "content": "Judge JSON"}])

    def test_http_errors_are_actionable_without_secret_error_bodies(self):
        for status, message in ((401, "authentication"), (403, "denied"),
                                (429, "quota"), (400, "HTTP 400"), (404, "HTTP 404")):
            with self.subTest(status=status):
                client = self.client(lambda r: httpx.Response(
                    status, json={"error": {"message": "test-secret", "type": "api_error"}},
                ))
                with self.assertRaisesRegex(ModelAPIError, message) as caught:
                    ModelSession(client, self.config).run("JSON")
                self.assertNotIn("test-secret", str(caught.exception))
                self.assertTrue(caught.exception.__suppress_context__)

    def test_connection_and_timeout_errors_are_reported(self):
        for error, message in ((httpx.ConnectError, "connect"), (httpx.ReadTimeout, "timed out")):
            with self.subTest(error=error):
                def fail(request):
                    raise error("test-secret", request=request)
                with self.assertRaisesRegex(ModelAPIError, message):
                    ModelSession(self.client(fail), self.config).run("JSON")

    def test_incomplete_empty_and_refusal_responses_do_not_enter_history(self):
        incomplete = response_payload()
        incomplete["status"] = "incomplete"
        refusal = response_payload()
        refusal["output"][1]["content"] = [{"type": "refusal", "refusal": "Cannot comply"}]
        for payload in (incomplete, response_payload(""), refusal):
            with self.subTest(payload=payload):
                payloads = iter((payload, response_payload()))
                session = ModelSession(self.client(lambda r: httpx.Response(200, json=next(payloads))),
                                       self.config)
                with self.assertRaises(ModelAPIError):
                    session.run("Failed JSON request")
                session.run("New JSON request")
                self.assertEqual(self.requests[-1]["input"],
                                 [{"role": "user", "content": "New JSON request"}])

    def test_sdk_retries_transient_errors_with_same_input(self):
        count = 0

        def transient(request):
            nonlocal count
            count += 1
            if count == 1:
                return httpx.Response(429, headers={"retry-after-ms": "1"},
                                      json={"error": {"message": "busy"}})
            return httpx.Response(200, json=response_payload())

        session = ModelSession(self.client(transient, retries=1), replace(self.config, max_retries=1))
        self.assertEqual(json.loads(session.run("JSON").final_response), {"status": "ok"})
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[0], self.requests[1])

    def test_empty_prompt_is_rejected_before_http(self):
        session = ModelSession(self.client(lambda r: self.fail("Unexpected HTTP request")), self.config)
        for prompt in ("", "  ", None):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                session.run(prompt)
        self.assertEqual(self.requests, [])


if __name__ == "__main__":
    unittest.main()
