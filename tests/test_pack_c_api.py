import asyncio
import contextlib
import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gemini_translator.api.errors import (
    ModelNotFoundError,
    NetworkError,
    PartialGenerationError,
    RateLimitExceededError,
    ValidationFailedError,
)
from gemini_translator.api.handlers.deepseek import DeepseekApiHandler
from gemini_translator.api.handlers.gemini import GeminiApiHandler
from gemini_translator.api.handlers.gumloop import GumloopApiHandler
from gemini_translator.api.handlers.huggingface import HuggingFaceApiHandler
from gemini_translator.api.handlers.local import LocalApiHandler
from gemini_translator.api.handlers.openrouter import OpenRouterApiHandler
from gemini_translator.api.handlers.workascii_chatgpt import WorkAsciiChatGptApiHandler
from gemini_translator.api.managers import ApiKeyManager


def _make_worker(provider_config=None, model_config=None, api_key="test-key-1234"):
    return SimpleNamespace(
        provider_config=provider_config or {"is_async": True, "base_timeout": 120},
        model_config=model_config or {"id": "test-model", "min_thinking_budget": False},
        prompt_builder=SimpleNamespace(system_instruction=None),
        temperature=0.2,
        temperature_override_enabled=False,
        api_key=api_key,
        model_id="test-model",
        events=[],
        _post_event=lambda name, data=None: None,
    )


class _EventRecordingWorker:
    def __init__(self, provider_config=None, model_config=None, api_key="test-key-1234"):
        self.provider_config = provider_config or {"is_async": True, "base_timeout": 120}
        self.model_config = model_config or {"id": "test-model", "min_thinking_budget": False}
        self.prompt_builder = SimpleNamespace(system_instruction=None)
        self.temperature = 0.2
        self.temperature_override_enabled = False
        self.api_key = api_key
        self.model_id = self.model_config.get("id", "test-model")
        self.events = []

    def _post_event(self, name, data=None):
        self.events.append((name, data or {}))


class _FakeStreamContent:
    def __init__(self, chunks, error_after=None):
        self._chunks = list(chunks)
        self._error_after = error_after

    async def iter_any(self):
        for chunk in self._chunks:
            yield chunk
        if self._error_after is not None:
            raise self._error_after

    def __aiter__(self):
        return self._line_iter()

    async def _line_iter(self):
        for chunk in self._chunks:
            yield chunk
        if self._error_after is not None:
            raise self._error_after


class _FakeResponse:
    def __init__(self, status=200, chunks=None, json_data=None, text_data="", error_after=None):
        self.status = status
        self.content = _FakeStreamContent(chunks or [], error_after=error_after)
        self._json_data = json_data
        self._text_data = text_data

    async def text(self):
        return self._text_data

    async def read(self):
        if self._text_data:
            return self._text_data.encode("utf-8")
        return json.dumps(self._json_data or {}).encode("utf-8")

    async def json(self):
        return self._json_data

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeSession:
    def __init__(self, response):
        self._response = response

    def post(self, *args, **kwargs):
        return self._response


class GeminiHandlerPackCTests(unittest.TestCase):
    def _make_handler(self):
        handler = GeminiApiHandler(_EventRecordingWorker())
        handler.default_url = "https://example.invalid/v1beta/models/gemini:generateContent?key=k"
        handler.worker.model_id = "gemini-2.5-pro"
        return handler

    def test_stream_incremental_utf8_and_thought_filtering(self):
        handler = self._make_handler()
        payload_1 = json.dumps(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "Внутренние размышления"},
                                {"text": "Привет, мир!"},
                            ]
                        }
                    }
                ]
            },
            ensure_ascii=False,
        )
        payload_2 = json.dumps(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": " Финал."}]},
                        "finishReason": "STOP",
                    }
                ]
            },
            ensure_ascii=False,
        )
        raw_bytes = f"[{payload_1},{payload_2}]".encode("utf-8")
        split_idx = raw_bytes.index("Привет".encode("utf-8")) + 1
        chunks = [raw_bytes[:split_idx], raw_bytes[split_idx:]]

        fake_session = _FakeSession(_FakeResponse(status=200, chunks=chunks))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            result = asyncio.run(handler.call_api("prompt", "[GEMINI]", use_stream=True))

        self.assertEqual(result, "Привет, мир! Финал.")

    def test_stream_error_with_collected_text_raises_partial_generation_error(self):
        handler = self._make_handler()
        payload_1 = json.dumps(
            {"candidates": [{"content": {"parts": [{"text": "Частичный перевод"}]}}]},
            ensure_ascii=False,
        )
        raw_bytes = f"[{payload_1}".encode("utf-8")
        fake_session = _FakeSession(
            _FakeResponse(
                status=200,
                chunks=[raw_bytes],
                error_after=aiohttp.ClientPayloadError("stream dropped"),
            )
        )

        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(PartialGenerationError) as caught:
                asyncio.run(handler.call_api("prompt", "[GEMINI]", use_stream=True))

        self.assertEqual(caught.exception.partial_text, "Частичный перевод")

    def test_stream_trailing_incomplete_utf8_bytes_decoded_with_replace(self):
        handler = self._make_handler()
        payload_1 = json.dumps(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Текст"}]},
                        "finishReason": "STOP",
                    }
                ]
            },
            ensure_ascii=False,
        )
        # Trailing incomplete UTF-8 lead byte after closing bracket triggers decoder final=True
        raw_bytes = f"[{payload_1}]".encode("utf-8") + b"\xd0"
        fake_session = _FakeSession(_FakeResponse(status=200, chunks=[raw_bytes]))

        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            result = asyncio.run(handler.call_api("prompt", "[GEMINI]", use_stream=True))

        self.assertEqual(result, "Текст")

    def test_non_stream_filters_thought_parts(self):
        handler = self._make_handler()
        response_json = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "hidden thought"},
                            {"text": "Видимый перевод"},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ]
        }
        fake_session = _FakeSession(_FakeResponse(status=200, json_data=response_json))

        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            result = asyncio.run(handler.call_api("prompt", "[GEMINI]", use_stream=False))

        self.assertEqual(result, "Видимый перевод")


class HuggingFaceHandlerPackCTests(unittest.TestCase):
    def _make_handler(self):
        handler = HuggingFaceApiHandler(_EventRecordingWorker())
        handler.base_url = "https://router.huggingface.co/v1/chat/completions"
        handler.worker.api_key = "hf_test_1234"
        handler.worker.model_id = "test-model"
        return handler

    def test_typed_exceptions_are_reraised_without_wrapping(self):
        handler = self._make_handler()

        for status, expected_exc in (
            (401, RateLimitExceededError),
            (404, ModelNotFoundError),
            (500, NetworkError),
        ):
            fake_session = _FakeSession(_FakeResponse(status=status, text_data="error"))
            with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
                with self.assertRaises(expected_exc):
                    asyncio.run(handler.call_api("prompt", "[HF]", use_stream=False))

        length_json = {
            "choices": [{"finish_reason": "length", "message": {"content": "Обрезанный"}}]
        }
        fake_session = _FakeSession(_FakeResponse(status=200, json_data=length_json))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(PartialGenerationError) as caught:
                asyncio.run(handler.call_api("prompt", "[HF]", allow_incomplete=False, use_stream=False))
        self.assertEqual(caught.exception.partial_text, "Обрезанный")


class LocalHandlerPackCTests(unittest.TestCase):
    def _make_handler(self):
        worker = _EventRecordingWorker(
            provider_config={"base_url": "http://127.0.0.1:11434/v1/chat/completions", "is_async": False},
            model_config={"id": "local-model", "base_url": "http://127.0.0.1:11434/v1/chat/completions"},
        )
        handler = LocalApiHandler(worker)
        handler.setup_client(SimpleNamespace(api_key="local-key"))
        return handler, worker

    def _post_response(self, finish_reason, content):
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]},
        )

    def test_length_finish_reason_allow_incomplete_true_returns_content_with_log(self):
        handler, worker = self._make_handler()
        with patch("gemini_translator.api.handlers.local.requests.post", return_value=self._post_response("length", "частичный")):
            result = handler.call_api("prompt", "[LOCAL]", allow_incomplete=True)

        self.assertEqual(result, "частичный")
        self.assertTrue(
            any("обрезан лимитом" in payload.get("message", "") for evt, payload in worker.events if evt == "log_message")
        )

    def test_length_finish_reason_allow_incomplete_false_raises_partial_not_validation(self):
        handler, _worker = self._make_handler()
        with patch("gemini_translator.api.handlers.local.requests.post", return_value=self._post_response("length", "частичный")):
            with self.assertRaises(PartialGenerationError) as caught:
                handler.call_api("prompt", "[LOCAL]", allow_incomplete=False)

        self.assertEqual(caught.exception.partial_text, "частичный")
        self.assertEqual(caught.exception.reason, "LENGTH")

    def test_other_finish_reason_raises_validation_failed(self):
        handler, _worker = self._make_handler()
        with patch("gemini_translator.api.handlers.local.requests.post", return_value=self._post_response("content_filter", "")):
            with self.assertRaises(ValidationFailedError):
                handler.call_api("prompt", "[LOCAL]", allow_incomplete=False)


class OpenRouterDeepseekGumloopPackCTests(unittest.TestCase):
    def test_openrouter_stream_error_and_empty_and_non_stream_length(self):
        handler = OpenRouterApiHandler(_EventRecordingWorker())
        handler.is_dynamic_local = False
        handler.base_url = "https://openrouter.ai/api/v1/chat/completions"
        handler.worker.api_key = "or-key"
        handler.worker.model_id = "test-model"

        # 1. SSE error with collected text -> PartialGenerationError
        chunks_partial_err = [
            b'data: {"choices":[{"delta":{"content":"Part 1"}}]}\n',
            b'data: {"error":{"message":"upstream error","code":502}}\n',
        ]
        fake_session = _FakeSession(_FakeResponse(status=200, chunks=chunks_partial_err))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(PartialGenerationError) as caught:
                asyncio.run(handler.call_api("prompt", "[OR]", use_stream=True))
        self.assertEqual(caught.exception.partial_text, "Part 1")

        # 2. SSE error without collected text -> NetworkError
        chunks_empty_err = [b'data: {"error":{"message":"bad gateway"}}\n']
        fake_session = _FakeSession(_FakeResponse(status=200, chunks=chunks_empty_err))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(NetworkError):
                asyncio.run(handler.call_api("prompt", "[OR]", use_stream=True))

        # 3. Empty/whitespace stream -> ValidationFailedError
        chunks_blank = [b'data: {"choices":[{"delta":{"content":"   "},"finish_reason":"stop"}]}\n', b"data: [DONE]\n"]
        fake_session = _FakeSession(_FakeResponse(status=200, chunks=chunks_blank))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(ValidationFailedError):
                asyncio.run(handler.call_api("prompt", "[OR]", use_stream=True))

        # 4. Non-stream finish_reason == "length"
        length_json = {"choices": [{"finish_reason": "length", "message": {"content": "Обрезано"}}]}
        fake_session = _FakeSession(_FakeResponse(status=200, json_data=length_json))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(PartialGenerationError) as caught_non_stream:
                asyncio.run(handler.call_api("prompt", "[OR]", allow_incomplete=False, use_stream=False))
        self.assertEqual(caught_non_stream.exception.partial_text, "Обрезано")

        fake_session = _FakeSession(_FakeResponse(status=200, json_data=length_json))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            ok_text = asyncio.run(handler.call_api("prompt", "[OR]", allow_incomplete=True, use_stream=False))
        self.assertEqual(ok_text, "Обрезано")

    def test_deepseek_no_key_leak_in_stderr_and_stream_checks(self):
        handler = DeepseekApiHandler(_EventRecordingWorker())
        stderr_buf = io.StringIO()
        with patch.object(handler, "_proactive_session_init"), contextlib.redirect_stderr(stderr_buf):
            handler.setup_client(SimpleNamespace(api_key="sk-secret-key-9876"))

        stderr_out = stderr_buf.getvalue()
        self.assertNotIn("DPHN DIAG", stderr_out)
        self.assertNotIn("sk-sec", stderr_out)
        self.assertNotIn("9876", stderr_out)

        # SSE error with collected text -> PartialGenerationError
        chunks_partial_err = [
            b'data: {"choices":[{"delta":{"content":"Half"}}]}\n',
            b'data: {"error":{"message":"server overloaded"}}\n',
        ]
        fake_session = _FakeSession(_FakeResponse(status=200, chunks=chunks_partial_err))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(PartialGenerationError) as caught:
                asyncio.run(handler.call_api("prompt", "[DS]", use_stream=True))
        self.assertEqual(caught.exception.partial_text, "Half")

        # SSE error without collected text -> NetworkError
        fake_session = _FakeSession(_FakeResponse(status=200, chunks=[b'data: {"error":{"message":"fail"}}\n']))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(NetworkError):
                asyncio.run(handler.call_api("prompt", "[DS]", use_stream=True))

        # Empty stream -> ValidationFailedError
        chunks_blank = [b'data: {"choices":[{"delta":{"content":"  \\n "},"finish_reason":"stop"}]}\n', b"data: [DONE]\n"]
        fake_session = _FakeSession(_FakeResponse(status=200, chunks=chunks_blank))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(ValidationFailedError):
                asyncio.run(handler.call_api("prompt", "[DS]", use_stream=True))

    def test_gumloop_stream_error_with_partial_text_respects_allow_incomplete(self):
        handler = GumloopApiHandler(_EventRecordingWorker())
        handler._api_key = "gl-key"
        handler._user_id = "user-1"
        handler.base_url = "https://ws.gumloop.com/api/v1/chat/completions"

        chunks = [
            b'data: {"choices":[{"delta":{"content":"Partial gumloop"}}]}\n',
            b'data: {"error":{"code":500,"message":"upstream crashed"}}\n',
        ]
        fake_session = _FakeSession(_FakeResponse(status=200, chunks=chunks))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(PartialGenerationError) as caught:
                asyncio.run(handler.call_api("prompt", "[GL]", allow_incomplete=False, use_stream=True))
        self.assertEqual(caught.exception.partial_text, "Partial gumloop")

        fake_session = _FakeSession(_FakeResponse(status=200, chunks=chunks))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            res = asyncio.run(handler.call_api("prompt", "[GL]", allow_incomplete=True, use_stream=True))
        self.assertEqual(res, "Partial gumloop")

        fake_session = _FakeSession(_FakeResponse(status=200, chunks=[b'data: {"error":{"code":500,"message":"boom"}}\n']))
        with patch.object(handler, "_get_or_create_session_internal", AsyncMock(return_value=fake_session)):
            with self.assertRaises(NetworkError):
                asyncio.run(handler.call_api("prompt", "[GL]", allow_incomplete=False, use_stream=True))


class WorkAsciiSlotReleasePackCTests(unittest.TestCase):
    def test_cancelled_call_releases_slot_and_avoids_deadlock(self):
        handler = WorkAsciiChatGptApiHandler(_EventRecordingWorker())
        handler.refresh_every_requests = 1

        async def scenario():
            started = asyncio.Event()

            async def slow_send_command(*_args, **_kwargs):
                started.set()
                await asyncio.sleep(10)
                return {"ok": True, "text": "never"}

            terminate_mock = AsyncMock()
            with patch.object(handler, "_ensure_bridge_ready", AsyncMock()), \
                 patch.object(handler, "_terminate_bridge", terminate_mock), \
                 patch.object(handler, "_send_command", side_effect=slow_send_command):
                task = asyncio.create_task(handler.call_api("prompt", "[WA]"))
                await started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            terminate_mock.assert_awaited_once()
            self.assertEqual(handler._active_bridge_calls, 0)

            # Even if a restart is pending, acquiring the next slot must not deadlock
            handler._bridge_restart_pending = True
            with patch.object(handler, "_ensure_bridge_ready", AsyncMock()), \
                 patch.object(handler, "_terminate_bridge", AsyncMock()), \
                 patch.object(handler, "_send_command", AsyncMock(return_value={"ok": True, "text": "Готово"})):
                result = await asyncio.wait_for(handler.call_api("prompt", "[WA]"), timeout=1.0)

            self.assertEqual(result, "Готово")
            self.assertEqual(handler._active_bridge_calls, 0)

        asyncio.run(scenario())


class ApiKeyManagerPackCTests(unittest.TestCase):
    def test_get_status_counts_never_goes_negative_on_overlapping_sets(self):
        mgr = ApiKeyManager(["k1", "k2", "k3"])
        k1 = mgr.get_next_available_key()
        self.assertEqual(k1, "k1")
        mgr.pause_key("k1")
        mgr.mark_key_exhausted("k1")
        k2 = mgr.get_next_available_key()
        self.assertEqual(k2, "k2")
        mgr.pause_key("k2")

        counts = mgr.get_status_counts()
        self.assertEqual(counts["total"], 3)
        self.assertEqual(counts["active"], 2)
        self.assertEqual(counts["paused"], 2)
        self.assertEqual(counts["exhausted"], 1)
        self.assertEqual(counts["reserve"], 1)

    def test_get_map_returns_copy(self):
        mgr = ApiKeyManager(["k1", "k2"])
        mgr.update_map({"w1": "k1"})
        snapshot = mgr.get_map()
        snapshot["w2"] = "k2"
        self.assertEqual(mgr.get_map(), {"w1": "k1"})


if __name__ == "__main__":
    unittest.main()
