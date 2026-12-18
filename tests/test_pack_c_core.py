from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
import threading
import unittest
import uuid
import zipfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtWidgets

from gemini_translator.api import config as api_config
from gemini_translator.api.errors import PartialGenerationError, ValidationFailedError
from gemini_translator.core.chunk_assembler import ChunkAssembler
from gemini_translator.core.task_manager import ChapterQueueManager, tuple_serializer
from gemini_translator.core.translation_engine import TranslationEngine
from gemini_translator.core.worker import UniversalWorker
from gemini_translator.core.worker_helpers.prompt_builder import PromptBuilder
from gemini_translator.core.worker_helpers.taskers.epub_chunk_processor import EpubChunkProcessor
from gemini_translator.core.worker_helpers.taskers.glossary_batch_processor import GlossaryBatchProcessor


class _DummyBus(QtCore.QObject):
    event_posted = QtCore.pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self._data_store = {}
        self._lock = threading.Lock()

    def set_data(self, key: str, value):
        with self._lock:
            self._data_store[key] = value

    def pop_data(self, key: str, default=None):
        with self._lock:
            return self._data_store.pop(key, default)

    def get_data(self, key: str, default=None):
        with self._lock:
            return self._data_store.get(key, default)


def _ensure_qt_app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    if not hasattr(app, "event_bus") or not hasattr(app.event_bus, "pop_data"):
        app.event_bus = _DummyBus()
    if not hasattr(app, "main_db_connection"):
        app.main_db_connection = sqlite3.connect(
            api_config.SHARED_DB_URI,
            uri=True,
            check_same_thread=False,
        )
        app.main_db_connection.row_factory = sqlite3.Row
    return app


class _StubPromptBuilder:
    def _replace_media_with_placeholders(self, html_content, return_maps=False):
        if return_maps:
            return ({}, {}), html_content
        return html_content

    def prepare_for_api(self, **kwargs):
        return "PROMPT", None, "report"


class _StubContextManager:
    use_jieba_for_glossary = False

    def prepare_html_for_translation(self, html_content):
        return html_content


class _StubHandler:
    def __init__(self, side_effect=None, responses=None):
        self._side_effect = side_effect
        self._responses = responses or []
        self.supports_glossary_stream = bool(responses is not None)
        self.glossary_stream_max_turn_bytes = 170 * 1024
        self._NO_TOOLS_ONLY_DIRECTIVE = ""

    async def execute_api_call(self, *args, **kwargs):
        if callable(self._side_effect):
            return await self._side_effect(*args, **kwargs)
        raise self._side_effect

    async def call_glossary_stream(self, setup_prompt, chapter_prompts, log_prefix):
        return list(self._responses)


class _StubWorker:
    def __init__(self, handler=None, new_terms_limit=0, merge_mode="supplement"):
        self.system_instruction = ""
        self.force_accept = False
        self.use_json_epub_pipeline = False
        self.prompt_builder = _StubPromptBuilder()
        self.context_manager = _StubContextManager()
        self.response_parser = SimpleNamespace(_restore_media_from_placeholders=lambda translated_content, original_content_for_map_building: translated_content)
        self.api_handler_instance = handler
        self.events = []
        self.worker_id = "worker-abcd"
        self.new_terms_limit = new_terms_limit
        self.glossary_merge_mode = merge_mode
        self.glossary_generation_prompt = "Extract terms"
        self.send_notes_in_sequence = True
        self.initial_glossary_list = []
        self.glossary_translation_epub = None
        self.task_manager = MagicMock()
        self.task_manager._get_task_display_name.return_value = "test-task"

    def _post_event(self, name, data=None):
        self.events.append((name, data or {}))

    def debug_operation_context(self, operation_context=None):
        from contextlib import nullcontext
        return nullcontext()


class EpubChunkProcessorPartialMergeTests(unittest.TestCase):
    def test_repeated_partial_generation_error_merges_previous_partial_with_overlap_guard(self):
        overlap = "<p>Shared paragraph longer than twenty four chars.</p>"
        prev_partial = f"<p>First half translated.</p>{overlap}"
        new_partial = f"```html\n{overlap}<p>Second half interrupted.</p>\n```"

        worker = _StubWorker(
            handler=_StubHandler(side_effect=PartialGenerationError("truncated", new_partial, "MAX_TOKENS"))
        )
        processor = EpubChunkProcessor(worker)

        task_payload = (
            "epub_chunk",
            "book.epub",
            "Text/ch1.xhtml",
            "<p>Source 1</p><p>Shared</p><p>Source 2</p>",
            0,
            1,
            "<html><body>",
            "</body></html>",
            prev_partial,
        )

        with self.assertRaises(PartialGenerationError) as ctx:
            asyncio.run(processor.execute((uuid.uuid4(), task_payload), use_stream=False))

        self.assertEqual(
            ctx.exception.partial_text,
            f"<p>First half translated.</p>{overlap}<p>Second half interrupted.</p>",
        )

    def test_repeated_partial_generation_error_preserves_previous_partial_when_new_partial_empty(self):
        prev_partial = "<p>First half already translated.</p>"
        worker = _StubWorker(
            handler=_StubHandler(side_effect=PartialGenerationError("truncated", "", "MAX_TOKENS"))
        )
        processor = EpubChunkProcessor(worker)

        task_payload = (
            "epub_chunk",
            "book.epub",
            "Text/ch1.xhtml",
            "<p>Source</p>",
            0,
            1,
            "<html><body>",
            "</body></html>",
            prev_partial,
        )

        with self.assertRaises(PartialGenerationError) as ctx:
            asyncio.run(processor.execute((uuid.uuid4(), task_payload), use_stream=False))

        self.assertEqual(ctx.exception.partial_text, prev_partial)


class WorkerCancellationAndTaskDoneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _ensure_qt_app()

    def setUp(self):
        self.task_manager = ChapterQueueManager(event_bus=self.app.event_bus)
        with self.task_manager._get_write_conn() as conn:
            conn.execute("DELETE FROM chunk_results")
            conn.execute("DELETE FROM tasks")

    def test_async_processing_loop_cancels_active_tasks_on_cancel(self):
        worker = UniversalWorker.__new__(UniversalWorker)
        QtCore.QObject.__init__(worker)
        worker.bus = self.app.event_bus
        worker.session_id = "sess-1"
        worker.worker_id = "worker-1234"
        worker.api_key = "key-1234"
        worker.brigade_size = 2
        worker.is_shutting_down = False
        worker.is_cancelled = False
        worker.rpm_limiter = SimpleNamespace(can_proceed=lambda: True)
        worker.check_session = lambda: True

        task_cancelled = False
        task_started = asyncio.Event()

        async def fake_process(_task_info):
            nonlocal task_cancelled
            task_started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                task_cancelled = True
                raise

        tasks_left = [(uuid.uuid4(), ("epub", "book.epub", "ch1.xhtml"))]
        worker.task_manager = SimpleNamespace(
            has_pending_tasks=lambda: bool(tasks_left),
            get_next_task=lambda _wid: tasks_left.pop(0) if tasks_left else None,
        )
        worker._process_single_task_with_retries = fake_process

        async def run_and_cancel():
            loop_task = asyncio.create_task(worker._async_processing_loop())
            await task_started.wait()
            worker.cancel()
            await asyncio.wait_for(loop_task, timeout=1.5)

        asyncio.run(run_and_cancel())
        self.assertTrue(task_cancelled)

    def test_worker_cancel_does_not_rescue_until_run_finally(self):
        tm = MagicMock()
        worker = UniversalWorker.__new__(UniversalWorker)
        QtCore.QObject.__init__(worker)
        worker.bus = self.app.event_bus
        worker.worker_id = "worker-9999"
        worker.api_key = "key-9999"
        worker.session_id = "sess-1"
        worker.task_manager = tm
        worker.is_cancelled = False
        worker.client_map = {"key-9999": object()}
        worker.proxy_settings = {}
        worker.provider_config = {"needs_warmup": False}
        worker.api_handler_instance = SimpleNamespace(
            setup_client=lambda **kwargs: True,
            _close_thread_session_internal=AsyncMock(return_value=None),
        )

        worker.cancel()
        tm.rescue_task_by_worker_id.assert_not_called()

        async def noop_loop():
            return None

        worker._async_processing_loop = noop_loop
        with patch("gemini_translator.core.worker.get_worker_loop", return_value=asyncio.new_event_loop()):
            worker.run()

        tm.rescue_task_by_worker_id.assert_called_once_with("worker-9999")

    def test_task_done_checks_current_worker_id_against_rescued_or_reassigned_task(self):
        self.task_manager.add_pending_tasks([("epub", "book.epub", "ch1.xhtml")])
        task_w1 = self.task_manager.get_next_task("worker-1")
        self.assertIsNotNone(task_w1)

        # Задача спасена и отдана другому воркеру
        self.assertTrue(self.task_manager.rescue_task_by_worker_id("worker-1"))
        task_w2 = self.task_manager.get_next_task("worker-2")
        self.assertEqual(task_w2[0], task_w1[0])

        # Запоздалый ответ от отменённого worker-1 не должен закрывать задачу
        self.task_manager.task_done("worker-1", task_w1)
        with self.task_manager._get_read_only_conn() as conn:
            row = conn.execute("SELECT status, worker_id FROM tasks WHERE task_id = ?", (str(task_w1[0]),)).fetchone()
        self.assertEqual(row["status"], "in_progress")
        self.assertEqual(row["worker_id"], "worker-2")

        # Актуальный worker-2 успешно закрывает задачу
        self.task_manager.task_done("worker-2", task_w2)
        with self.task_manager._get_read_only_conn() as conn:
            row = conn.execute("SELECT status, worker_id FROM tasks WHERE task_id = ?", (str(task_w1[0]),)).fetchone()
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["worker_id"], "worker-2")

    def test_task_done_allows_ui_action_on_pending_task(self):
        self.task_manager.add_pending_tasks([("epub", "book.epub", "ch_ui.xhtml")])
        pending = self.task_manager.get_all_pending_tasks()[0]

        self.task_manager.task_done("UI_ACTION", pending)
        with self.task_manager._get_read_only_conn() as conn:
            row = conn.execute("SELECT status, worker_id FROM tasks WHERE task_id = ?", (str(pending[0]),)).fetchone()
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["worker_id"], "UI_ACTION")


class TranslationEnginePauseAndResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _ensure_qt_app()

    def _make_engine(self):
        engine = TranslationEngine(
            context_manager=MagicMock(),
            settings_manager=MagicMock(),
            task_manager=MagicMock(),
            event_bus=self.app.event_bus,
        )
        engine.session_id = "sess-active"
        engine.api_key_manager = MagicMock()
        engine.active_workers_map = {"w-1": object()}
        engine.keys_map = {"w-1": "api-key-1", "api-key-1": "w-1"}
        engine._try_launch_replacement = MagicMock(return_value=False)
        engine._check_if_session_finished = MagicMock()
        return engine

    def test_temporary_pause_computes_int_delay_ms_and_binds_session_id(self):
        engine = self._make_engine()
        captured_calls = []

        def fake_single_shot(ms, callback):
            captured_calls.append((ms, callback))

        with patch("gemini_translator.core.translation_engine.QtCore.QTimer.singleShot", side_effect=fake_single_shot):
            engine._handle_fatal_error(
                "w-1",
                {"type": "temporary_pause", "exception": SimpleNamespace(delay_seconds=1.75)},
                worker_session="sess-active",
            )

        self.assertEqual(len(captured_calls), 1)
        delay_ms, callback = captured_calls[0]
        self.assertIsInstance(delay_ms, int)
        self.assertEqual(delay_ms, 1750)
        engine._try_launch_replacement.reset_mock()

        # Смена сессии блокирует пробуждение от старого таймера
        engine.session_id = "sess-next"
        callback()
        engine.api_key_manager.resume_key.assert_not_called()
        engine._try_launch_replacement.assert_not_called()

        # Совпадение session_id позволяет снять ключ с паузы
        engine.session_id = "sess-active"
        callback()
        engine.api_key_manager.resume_key.assert_called_once_with("api-key-1")
        engine._try_launch_replacement.assert_called_once()

    def test_temporary_pause_handles_none_and_subsecond_delay(self):
        engine = self._make_engine()
        captured_ms = []

        with patch(
            "gemini_translator.core.translation_engine.QtCore.QTimer.singleShot",
            side_effect=lambda ms, cb: captured_ms.append(ms),
        ):
            engine._handle_fatal_error(
                "w-1",
                {"type": "temporary_pause", "exception": SimpleNamespace(delay_seconds=None)},
                worker_session="sess-active",
            )
            engine.shutting_down_workers.clear()
            engine._handle_fatal_error(
                "w-1",
                {"type": "temporary_pause", "exception": SimpleNamespace(delay_seconds=0.2)},
                worker_session="sess-active",
            )

        self.assertEqual(captured_ms, [60000, 1000])
        self.assertTrue(all(isinstance(ms, int) for ms in captured_ms))


class ChunkAssemblerCleanupAndSqlEscapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _ensure_qt_app()

    def setUp(self):
        self.task_manager = ChapterQueueManager(event_bus=self.app.event_bus)
        self.app.task_manager = self.task_manager
        with self.task_manager._get_write_conn() as conn:
            conn.execute("DELETE FROM chunk_results")
            conn.execute("DELETE FROM tasks")

    def test_chunk_assembler_cleanup_stops_timer_and_disconnects_bus(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            assembler = ChunkAssembler(tmpdir, MagicMock())
            assembler._assembly_timer.start(10000)
            self.assertTrue(assembler._assembly_timer.isActive())

            assembler.cleanup()

            self.assertFalse(assembler._assembly_timer.isActive())
            self.app.event_bus.event_posted.emit({
                "event": "chunk_task_completed",
                "data": {"chapter_path": "Text/ch1.xhtml"},
            })
            self.assertFalse(assembler._assembly_timer.isActive())

    def test_translation_engine_end_session_calls_chunk_assembler_cleanup(self):
        engine = TranslationEngine(
            context_manager=MagicMock(),
            settings_manager=MagicMock(),
            task_manager=self.task_manager,
            event_bus=self.app.event_bus,
        )
        engine.session_id = "sess-to-end"
        engine.summary_shown_for_session = False
        assembler = MagicMock()
        engine.chunk_assembler = assembler

        engine._end_session("done")

        assembler.cleanup.assert_called_once()
        self.assertIsNone(engine.chunk_assembler)

    def test_run_final_assembly_check_matches_backslash_paths_in_sql_like(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            chapter_path = r"Text\ch1.xhtml"
            payload = ("epub_chunk", "book.epub", chapter_path, "<p>src</p>", 0, 1, "<body>", "</body>")
            with self.task_manager._get_write_conn() as conn:
                conn.execute(
                    "INSERT INTO tasks (task_id, payload, status, sequence) VALUES (?, ?, 'completed', 0)",
                    ("chunk-bs-1", json.dumps(payload, default=tuple_serializer)),
                )

            assembler = ChunkAssembler(tmpdir, MagicMock())
            self.addCleanup(assembler.cleanup)
            scheduled = []

            with patch(
                "gemini_translator.core.chunk_assembler.QtCore.QTimer.singleShot",
                side_effect=lambda _ms, fn: scheduled.append(fn),
            ):
                assembler.run_final_assembly_check(chapter_paths=[chapter_path])

            self.assertEqual(len(scheduled), 1)


class PromptBuilderChainStartsTests(unittest.TestCase):
    def test_previous_chapter_for_checks_membership_across_all_chain_starts(self):
        builder = PromptBuilder(
            custom_prompt="PROMPT {text}",
            context_manager=None,
            use_system_instruction=False,
            sequential_mode=True,
            project_manager=None,
            sequential_chapter_order=[
                "Text/ch1.xhtml",
                "Text/ch2.xhtml",
                "Text/ch5.xhtml",
                "Text/ch6.xhtml",
            ],
            sequential_chain_starts=["Text/ch1.xhtml", "Text/ch5.xhtml"],
        )

        self.assertIsNone(builder._previous_chapter_for(["Text/ch1.xhtml"]))
        self.assertIsNone(builder._previous_chapter_for(["Text/ch5.xhtml"]))
        self.assertEqual(builder._previous_chapter_for(["Text/ch2.xhtml"]), "Text/ch1.xhtml")
        self.assertEqual(builder._previous_chapter_for(["Text/ch6.xhtml"]), "Text/ch5.xhtml")


class GlossaryBatchProcessorFixesTests(unittest.TestCase):
    def _make_epub(self, path: str, chapters: dict[str, str]):
        with zipfile.ZipFile(path, "w") as zf:
            for name, html in chapters.items():
                zf.writestr(name, html)

    def test_anti_hallucination_filter_checks_chapter_text_not_user_prompt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            epub_path = os.path.join(tmpdir, "book.epub")
            self._make_epub(epub_path, {"ch1.xhtml": "<html><body><p>RealHero entered the room.</p></body></html>"})

            ai_json = json.dumps({
                "RealHero": {"rus": "РеальныйГерой", "note": "Персонаж"},
                "PromptOnlyTerm": {"rus": "ТерминИзПромпта", "note": "Галлюцинация"},
            }, ensure_ascii=False)

            worker = _StubWorker(handler=_StubHandler(side_effect=AsyncMock(return_value=ai_json)))
            worker.prompt_builder.prepare_for_glossary_generation = MagicMock(return_value=(
                "PROMPT WITH EXAMPLE PromptOnlyTerm AND TEXT RealHero",
                None,
                "",
                None,
                [],
            ))
            worker.task_manager.save_glossary_batch.return_value = {"new": 1, "updated": 0, "total": 1}

            processor = GlossaryBatchProcessor(worker)
            task_info = (uuid.uuid4(), ("glossary_batch_task", epub_path, ["ch1.xhtml"]))

            _, ok, status, _ = asyncio.run(processor.execute(task_info, use_stream=False))

            self.assertTrue(ok)
            self.assertEqual(status, "glossary_success")
            saved_list = worker.task_manager.save_glossary_batch.call_args.kwargs["glossary_list"]
            self.assertEqual([item["original"] for item in saved_list], ["RealHero"])

    def test_existing_originals_set_is_normalized_with_strip_lower(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            epub_path = os.path.join(tmpdir, "book.epub")
            self._make_epub(epub_path, {"ch1.xhtml": "<html><body><p>Hero met Villain today.</p></body></html>"})

            ai_json = json.dumps({
                "hero": {"rus": "Герой", "note": "Дубль в другом регистре"},
                "Villain": {"rus": "Злодей", "note": "Новый термин"},
            }, ensure_ascii=False)

            worker = _StubWorker(
                handler=_StubHandler(side_effect=AsyncMock(return_value=ai_json)),
                new_terms_limit=1,
                merge_mode="supplement",
            )
            worker.prompt_builder.prepare_for_glossary_generation = MagicMock(return_value=(
                "PROMPT Hero Villain",
                None,
                "",
                None,
                [{"original": " Hero "}],
            ))
            worker.task_manager.save_glossary_batch.return_value = {"new": 1, "updated": 0, "total": 1}

            processor = GlossaryBatchProcessor(worker)
            task_info = (uuid.uuid4(), ("glossary_batch_task", epub_path, ["ch1.xhtml"]))

            asyncio.run(processor.execute(task_info, use_stream=False))

            saved_list = worker.task_manager.save_glossary_batch.call_args.kwargs["glossary_list"]
            self.assertEqual([item["original"] for item in saved_list], ["Villain"])

    def test_glossary_stream_raises_validation_error_on_response_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            epub_path = os.path.join(tmpdir, "book.epub")
            self._make_epub(epub_path, {
                "ch1.xhtml": "<html><body><p>Alpha</p></body></html>",
                "ch2.xhtml": "<html><body><p>Beta</p></body></html>",
            })

            handler = _StubHandler(responses=['{"Alpha": {"rus": "Альфа", "note": ""}}', '{"Extra": {"rus": "Лишний", "note": ""}}'])
            handler.glossary_stream_max_turn_bytes = 500
            worker = _StubWorker(handler=handler)

            prompt_with_markers = (
                "Header\n"
                "[[[HERMES_GLOSSARY_DATA_START]]]"
                "Alpha\n\n-----\n\nBeta"
                "[[[HERMES_GLOSSARY_DATA_END]]]"
            )
            worker.prompt_builder.prepare_for_glossary_generation = MagicMock(return_value=(
                prompt_with_markers,
                None,
                "",
                None,
                [],
            ))

            processor = GlossaryBatchProcessor(worker)
            task_info = (uuid.uuid4(), ("glossary_batch_task", epub_path, ["ch1.xhtml", "ch2.xhtml"]))

            with patch(
                "gemini_translator.core.worker_helpers.taskers.glossary_batch_processor._build_glossary_stream_turns",
                return_value=("setup", ["turn1", "turn2", "turn3"], [[0], [1], [2]]),
            ):
                with self.assertRaises(ValidationFailedError):
                    asyncio.run(processor.execute(task_info, use_stream=True))


if __name__ == "__main__":
    unittest.main()
