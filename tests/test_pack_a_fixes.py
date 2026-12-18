import asyncio
import json
import os
import tempfile
import threading
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gemini_translator import realign, review
from gemini_translator.api import base as base_module
from gemini_translator.api.base import BaseApiHandler, get_worker_loop
from gemini_translator.api.errors import (
    ContentFilterError,
    LocationBlockedError,
    NetworkError,
    PartialGenerationError,
    RateLimitExceededError,
)
from gemini_translator.api.handlers.agy import AgyApiHandler
from gemini_translator.core.worker_helpers.rpm_limiter import RPMLimiter
from gemini_translator.core.worker_helpers.taskers.epub_single_file_processor import (
    EpubSingleFileProcessor,
)


class _DummySettingsManager:
    def __init__(self):
        self.decremented = 0

    def decrement_request_count(self, api_key, model_id):
        self.decremented += 1


class _BaseWorkerStub:
    def __init__(self, provider_config=None):
        self.provider_config = provider_config if provider_config is not None else {
            "is_async": True,
            "base_timeout": 1800,
        }
        self.model_config = {"id": "test-model"}
        self.api_key = "test-key-1234"
        self.model_id = "test-model"
        self.settings_manager = _DummySettingsManager()
        self.is_cancelled = False
        self.events = []

    def _post_event(self, name, data=None):
        self.events.append((name, data or {}))


class _FakeClientSession:
    def __init__(self, *args, **kwargs):
        self.closed = False
        self.kwargs = kwargs

    async def close(self):
        self.closed = True


class _FakeTCPConnector:
    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs


class BaseApiHandlerFixesTests(unittest.TestCase):
    def tearDown(self):
        loop = get_worker_loop()
        if not loop.is_closed():
            for attr in ("session",):
                sess = getattr(base_module._thread_local, attr, None)
                if sess is not None and not getattr(sess, "closed", True):
                    loop.run_until_complete(sess.close())
            loop.close()
        for attr in (
            "loop",
            "session",
            "session_proxy_signature",
            "session_timeout",
            "session_ssl_context_signature",
        ):
            if hasattr(base_module._thread_local, attr):
                delattr(base_module._thread_local, attr)

    def test_get_or_create_session_uses_provider_base_timeout_when_none(self):
        worker = _BaseWorkerStub({"is_async": True, "base_timeout": 1800})
        handler = BaseApiHandler(worker)
        loop = get_worker_loop()

        with patch("gemini_translator.api.base.aiohttp.ClientSession", _FakeClientSession), \
             patch("gemini_translator.api.base.aiohttp.TCPConnector", _FakeTCPConnector):
            handler._proactive_session_init()
            first = getattr(base_module._thread_local, "session")
            second = loop.run_until_complete(handler._get_or_create_session_internal())

        self.assertIs(first, second)
        self.assertFalse(first.closed)
        self.assertEqual(first.kwargs["timeout"].total, 1800)

    def test_get_or_create_session_falls_back_to_600_when_provider_config_missing(self):
        handler = BaseApiHandler(_BaseWorkerStub({}))
        loop = get_worker_loop()

        with patch("gemini_translator.api.base.aiohttp.ClientSession", _FakeClientSession), \
             patch("gemini_translator.api.base.aiohttp.TCPConnector", _FakeTCPConnector):
            session = loop.run_until_complete(handler._get_or_create_session_internal())

        self.assertEqual(session.kwargs["timeout"].total, 600)

    def test_cannot_connect_to_host_uses_ascii_c_and_raises_network_error(self):
        handler = BaseApiHandler(_BaseWorkerStub())
        with self.assertRaises(NetworkError):
            handler._process_exception_and_counters(RuntimeError("Cannot connect to host example.com:443"))

    def test_403_does_not_overwrite_already_classified_exceptions(self):
        handler = BaseApiHandler(_BaseWorkerStub())

        with self.assertRaises(RateLimitExceededError):
            handler._process_exception_and_counters(RateLimitExceededError("HTTP 403 quota exhausted"))

        with self.assertRaises(NetworkError):
            handler._process_exception_and_counters(NetworkError("HTTP error 403 transient"))

        with self.assertRaises(LocationBlockedError):
            handler._process_exception_and_counters(RuntimeError("HTTP 403 Forbidden"))


class ReviewAndRealignFixesTests(unittest.TestCase):
    def _make_epub(self, path, chapter_rel="Text/ch1.xhtml", text="<p>One</p><p>Two</p>"):
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr(chapter_rel, f"<html><body>{text}</body></html>")

    def test_review_chapter_returns_silent_model_without_retries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_epub = os.path.join(tmpdir, "cn.epub")
            self._make_epub(cn_epub)
            with patch(
                "gemini_translator.review.call_model",
                side_effect=review.SilentModelError("silent timeout"),
            ) as mocked:
                res = review.review_chapter(
                    cn_epub=cn_epub,
                    chapter_rel="Text/ch1.xhtml",
                    translated_html="<p>Один</p><p>Два</p>",
                    glossary={},
                    prompt_template="{text}",
                    endpoint="agy",
                    headers={},
                    model_id="test-model",
                )

        self.assertEqual(mocked.call_count, 1)
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "silent_model")

    def test_review_package_returns_silent_model_without_retries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_epub = os.path.join(tmpdir, "cn.epub")
            self._make_epub(cn_epub, "Text/ch1.xhtml")
            with zipfile.ZipFile(cn_epub, "a") as zf:
                zf.writestr("Text/ch2.xhtml", "<html><body><p>Three</p></body></html>")

            for name in ("ch1_translated_agy.html", "ch2_translated_agy.html"):
                with open(os.path.join(tmpdir, name), "w", encoding="utf-8") as fh:
                    fh.write("<p>Перевод</p>")

            pm = SimpleNamespace(
                get_versions_for_original=lambda ch: {
                    "_translated_agy": f"{os.path.splitext(os.path.basename(ch))[0]}_translated_agy.html"
                }
            )
            with patch(
                "gemini_translator.review.call_model",
                side_effect=review.SilentModelError("silent"),
            ) as mocked:
                results = review.review_package(
                    cn_epub=cn_epub,
                    chapters=["Text/ch1.xhtml", "Text/ch2.xhtml"],
                    project_folder=tmpdir,
                    pm=pm,
                    suffix="_translated_agy",
                    glossary={},
                    prompt_template="{text}",
                    endpoint="agy",
                    headers={},
                    model_id="test-model",
                )

        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(len(results), 2)
        for _ch, item in results:
            self.assertFalse(item["ok"])
            self.assertEqual(item["status"], "silent_model")

    def test_realign_chapter_returns_silent_model_without_retries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src_epub = os.path.join(tmpdir, "src.epub")
            self._make_epub(src_epub)
            with patch(
                "gemini_translator.review.call_model",
                side_effect=review.SilentModelError("silent"),
            ) as mocked:
                res = realign.realign_chapter(
                    source_epub=src_epub,
                    chapter_rel="Text/ch1.xhtml",
                    translated_html="<p>Один</p>",
                    prompt_template="{text}",
                    endpoint="agy",
                    headers={},
                    model_id="test-model",
                )

        self.assertEqual(mocked.call_count, 1)
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "silent_model")

    def test_read_openai_sse_handles_split_utf8_and_trailing_line_without_newline(self):
        first_payload = json.dumps(
            {"choices": [{"delta": {"content": "Привет, мир!"}, "finish_reason": None}]},
            ensure_ascii=False,
        )
        # Split in the middle of a multi-byte Cyrillic UTF-8 character
        raw_first = f"data: {first_payload}\n".encode("utf-8")
        split_idx = raw_first.index("Привет".encode("utf-8")) + 1
        second_payload = json.dumps(
            {"choices": [{"delta": {"content": " Конец."}, "finish_reason": "stop"}]},
            ensure_ascii=False,
        )
        # No trailing newline on the final chunk
        raw_last = f"data: {second_payload}".encode("utf-8")

        chunks = [raw_first[:split_idx], raw_first[split_idx:], raw_last, b""]

        class _FakeResp:
            def read1(self, _n):
                return chunks.pop(0) if chunks else b""

        content, finish_reason, reasoning_chars = review._read_openai_sse(_FakeResp())
        self.assertEqual(content, "Привет, мир! Конец.")
        self.assertEqual(finish_reason, "stop")
        self.assertEqual(reasoning_chars, 0)


class AgyHandlerFixesTests(unittest.TestCase):
    def _make_handler(self):
        worker = _BaseWorkerStub({"is_async": True, "base_timeout": 120})
        handler = AgyApiHandler(worker)
        handler.binary = "/usr/bin/agy"
        handler.timeout = 5
        handler.model_id = "gemini-test"
        handler.extra_args = []
        return handler

    def test_non_success_quota_error_with_html_still_raises_rate_limit(self):
        handler = self._make_handler()
        stdout_text = "\n".join([
            json.dumps({
                "event": "result",
                "result": {
                    "status": "ERROR",
                    "error": "quota exceeded",
                    "response": "<p>Partial paragraph</p>",
                },
            })
        ])
        with self.assertRaises(RateLimitExceededError):
            handler._parse_stream_json(stdout_text, allow_incomplete=False)

    def test_non_success_truncation_raises_partial_when_not_allow_incomplete(self):
        handler = self._make_handler()
        stdout_text = "\n".join([
            json.dumps({
                "event": "result",
                "result": {
                    "status": "MAX_TOKENS",
                    "response": "<p>Первый абзац</p>",
                },
            })
        ])
        with self.assertRaises(PartialGenerationError) as caught:
            handler._parse_stream_json(stdout_text, allow_incomplete=False)
        self.assertEqual(caught.exception.partial_text, "<p>Первый абзац</p>")

        res = handler._parse_stream_json(stdout_text, allow_incomplete=True)
        self.assertEqual(res, "<p>Первый абзац</p>")

    def test_content_filter_phrases_ignore_plain_word_content(self):
        handler = self._make_handler()
        with self.assertRaises(NetworkError):
            handler._raise_for_cli_error(1, "empty content in message", "")

        with self.assertRaises(NetworkError):
            handler._raise_for_result_error({"status": "ERROR", "message": "content missing"})

        for phrase in (
            "content policy",
            "content filter",
            "safety filter",
            "prohibited_content",
            "content_filter",
        ):
            with self.assertRaises(ContentFilterError):
                handler._raise_for_result_error({"status": "ERROR", "message": phrase})
            with self.assertRaises(ContentFilterError):
                handler._raise_for_cli_error(1, phrase, "")

    def test_call_api_timeout_and_cancel_kill_and_wait_and_cleanup_tasks(self):
        handler = self._make_handler()
        handler.timeout = 0.05

        async def run_timeout():
            proc = MagicMock()
            proc.returncode = None
            proc.stdin = MagicMock()
            proc.stdin.write = MagicMock()
            proc.stdin.drain = AsyncMock()
            proc.stdin.close = MagicMock()
            proc.stdout = MagicMock()

            async def hang_readline():
                await asyncio.sleep(10)
                return b""

            proc.stdout.readline = hang_readline
            proc.stderr = MagicMock()

            async def hang_read(_n):
                await asyncio.sleep(10)
                return b""

            proc.stderr.read = hang_read
            proc.kill = MagicMock()

            async def fake_wait():
                proc.returncode = -9
                return -9

            proc.wait = AsyncMock(side_effect=fake_wait)

            with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
                with self.assertRaises(NetworkError):
                    await handler.call_api("prompt", "[AGY]")
            proc.kill.assert_called_once()
            proc.wait.assert_awaited_once()

        async def run_cancel():
            proc = MagicMock()
            proc.returncode = None
            proc.stdin = MagicMock()
            proc.stdin.write = MagicMock()
            proc.stdin.drain = AsyncMock()
            proc.stdin.close = MagicMock()
            proc.stdout = MagicMock()

            started = asyncio.Event()

            async def hang_readline():
                started.set()
                await asyncio.sleep(10)
                return b""

            proc.stdout.readline = hang_readline
            proc.stderr = MagicMock()

            async def hang_read(_n):
                await asyncio.sleep(10)
                return b""

            proc.stderr.read = hang_read
            proc.kill = MagicMock()

            async def fake_wait():
                proc.returncode = -9
                return -9

            proc.wait = AsyncMock(side_effect=fake_wait)

            with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
                task = asyncio.create_task(handler.call_api("prompt", "[AGY]"))
                await started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            proc.kill.assert_called_once()
            proc.wait.assert_awaited_once()

        asyncio.run(run_timeout())
        asyncio.run(run_cancel())


class RpmLimiterFixesTests(unittest.TestCase):
    def test_zero_or_negative_rpm_keeps_lock_and_accepts_delay_without_type_error(self):
        for val in (0, -5):
            limiter = RPMLimiter(val)
            self.assertIsInstance(limiter.lock, type(threading.Lock()))
            self.assertEqual(limiter.last_request_time, 0)
            self.assertTrue(limiter.can_proceed())
            self.assertEqual(limiter.get_rpm(), 0)
            limiter.decrease_rpm()
            self.assertEqual(limiter.get_rpm(), 0)
            limiter.update_last_request_time(30)
            limiter.update_last_request_time()
            limiter.sync_last_request_time(123.0)
            limiter.reset()


class EpubSingleFileProcessorLoggerTests(unittest.TestCase):
    def test_realign_and_substantial_fallback_use_module_logger(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            epub_path = os.path.join(tmpdir, "book.epub")
            chapter_path = "Text/ch1.xhtml"
            with zipfile.ZipFile(epub_path, "w") as zf:
                zf.writestr(chapter_path, "<html><body><p>Original text paragraph one.</p><p>Two.</p></body></html>")

            worker = SimpleNamespace(
                api_key="test-key-1234",
                is_cancelled=False,
                provider_config={"file_suffix": "_translated_agy", "name": "agy"},
                model_config={"id": "test"},
                output_folder=tmpdir,
                system_instruction="sys",
                force_accept=False,
                use_json_epub_pipeline=False,
                context_manager=SimpleNamespace(prepare_html_for_translation=lambda s: s),
                prompt_builder=SimpleNamespace(
                    _replace_media_with_placeholders=lambda s: s,
                    prepare_for_api=lambda body, sys_inst, current_chapters_list=None: ("prompt", None, None),
                ),
                response_parser=SimpleNamespace(
                    _restore_media_from_placeholders=lambda translated_content, original_content_for_map_building: translated_content,
                    process_and_save_single_file=lambda **kwargs: None,
                ),
                _post_event=lambda name, data=None: None,
            )
            self.assertFalse(hasattr(worker, "logger"))

            processor = EpubSingleFileProcessor(worker)
            long_translated = "<p>" + ("Переведённый текст " * 20) + "</p>"
            processor._execute_api_call = AsyncMock(return_value=long_translated)

            with patch(
                "gemini_translator.utils.realign.try_realign_translated_html",
                return_value=long_translated,
            ), patch(
                "gemini_translator.core.worker_helpers.taskers.epub_single_file_processor.logger"
            ) as mod_logger:
                result = asyncio.run(
                    processor.execute(("id-1", ("epub", epub_path, chapter_path)))
                )

            self.assertTrue(result[1])
            self.assertEqual(result[2], "SUCCESS")
            self.assertGreaterEqual(mod_logger.warning.call_count, 2)


if __name__ == "__main__":
    unittest.main()
