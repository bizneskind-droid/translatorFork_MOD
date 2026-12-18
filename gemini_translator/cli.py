from __future__ import annotations

import argparse
import contextlib
import datetime
import fnmatch
import html as html_lib
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class CliError(Exception):
    def __init__(self, message: str, *, exit_code: int = 2, payload: dict | None = None):
        super().__init__(message)
        self.exit_code = exit_code
        self.payload = payload or {}


@dataclass
class TaskPlan:
    chapters: list[str]
    payloads: list[tuple]
    task_chains: list[list[tuple]]
    settings: dict
    summary: dict


def _abs_path(path: str | os.PathLike | None) -> str:
    if not path:
        return ""
    return str(Path(path).expanduser().resolve())


def _load_json_file(path: str | os.PathLike | None, default: Any = None) -> Any:
    if not path:
        return default
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise CliError(f"JSON file not found: {path}")
    except json.JSONDecodeError as exc:
        raise CliError(f"Invalid JSON in {path}: {exc}")


def _load_text_file(path: str | os.PathLike | None) -> str | None:
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read()
    except FileNotFoundError:
        raise CliError(f"Text file not found: {path}")


def _write_json(payload: dict, *, pretty: bool = True) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2 if pretty else None)
    try:
        sys.stdout.write(text + "\n")
    except UnicodeEncodeError:
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()


@contextlib.contextmanager
def _redirect_internal_stdout_to_stderr():
    """Keep stdout machine-readable while existing app code keeps using print()."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _ensure_api_config_initialized():
    from .api import config as api_config

    api_config.initialize_configs()
    return api_config


def get_epub_chapters(epub_path: str) -> list[str]:
    from .utils.epub_tools import get_epub_chapter_order

    epub_path = _abs_path(epub_path)
    if not os.path.exists(epub_path):
        raise CliError(f"EPUB file not found: {epub_path}")
    chapters = get_epub_chapter_order(epub_path)
    if not chapters:
        raise CliError(f"No translatable HTML/XHTML chapters found in: {epub_path}")
    return list(chapters)


def _matches_patterns(path: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    normalized = path.replace("\\", "/")
    basename = os.path.basename(normalized)
    for pattern in patterns:
        pattern = str(pattern or "").strip()
        if not pattern:
            continue
        if fnmatch.fnmatch(normalized, pattern) or fnmatch.fnmatch(basename, pattern):
            return True
        if pattern.lower() in normalized.lower():
            return True
    return False


def select_chapters(
    epub_path: str,
    project_manager=None,
    *,
    mode: str = "pending",
    patterns: list[str] | None = None,
    offset: int = 0,
    limit: int | None = None,
) -> list[str]:
    mode = (mode or "pending").strip().lower()
    if mode not in {"all", "pending", "translated"}:
        raise CliError(f"Unsupported chapter mode: {mode}")

    chapters = get_epub_chapters(epub_path)
    patterns = patterns or []
    selected = [chapter for chapter in chapters if _matches_patterns(chapter, patterns)]

    if project_manager is not None and mode != "all":
        filtered = []
        for chapter in selected:
            has_translation = bool(project_manager.get_versions_for_original(chapter))
            if mode == "pending" and not has_translation:
                filtered.append(chapter)
            elif mode == "translated" and has_translation:
                filtered.append(chapter)
        selected = filtered

    offset = max(0, int(offset or 0))
    if offset:
        selected = selected[offset:]
    if limit is not None:
        limit = max(0, int(limit))
        selected = selected[:limit]
    return selected


def load_project_glossary(project_folder: str, glossary_path: str | None = None) -> dict[str, dict]:
    path = glossary_path or os.path.join(project_folder, "project_glossary.json")
    if not path or not os.path.exists(path):
        return {}
    data = _load_json_file(path, default=[])
    if isinstance(data, dict):
        result = {}
        for original, entry in data.items():
            if isinstance(entry, dict):
                result[str(original)] = {
                    "rus": str(entry.get("rus") or entry.get("translation") or ""),
                    "note": str(entry.get("note") or ""),
                }
            else:
                result[str(original)] = {"rus": str(entry or ""), "note": ""}
        return result
    if isinstance(data, list):
        result = {}
        for entry in data:
            if not isinstance(entry, dict):
                continue
            original = str(entry.get("original") or "").strip()
            if not original:
                continue
            result[original] = {
                "rus": str(entry.get("rus") or entry.get("translation") or ""),
                "note": str(entry.get("note") or ""),
            }
        return result
    raise CliError(f"Unsupported glossary format: {path}")


def _build_sequential_chapter_chains(chapters: list[str], split_count: int) -> list[list[str]]:
    if not chapters:
        return []
    try:
        split_count = int(split_count)
    except (TypeError, ValueError):
        split_count = 1
    split_count = max(1, min(split_count, len(chapters)))
    chains = []
    for index in range(split_count):
        start = (index * len(chapters)) // split_count
        end = ((index + 1) * len(chapters)) // split_count
        if start < end:
            chains.append(chapters[start:end])
    return chains


def _chapter_sizes(epub_path: str, chapters: list[str], project_manager=None) -> dict[str, int]:
    from .utils.epub_tools import get_epub_chapter_sizes_with_cache

    sizes = {}
    if project_manager is not None:
        sizes.update(get_epub_chapter_sizes_with_cache(project_manager, epub_path) or {})

    missing = [chapter for chapter in chapters if int(sizes.get(chapter, 0) or 0) <= 0]
    if missing:
        with zipfile.ZipFile(epub_path, "r") as archive:
            for chapter in missing:
                try:
                    sizes[chapter] = len(archive.read(chapter).decode("utf-8", "ignore"))
                except Exception:
                    sizes[chapter] = 0
    return {chapter: int(sizes.get(chapter, 0) or 0) for chapter in chapters}


def _payload_chapters(payload: tuple) -> list[str]:
    task_type = payload[0] if payload else ""
    if task_type in {"epub", "epub_chunk"}:
        return [str(payload[2])]
    if task_type == "epub_batch":
        return [str(item) for item in payload[2]]
    return []


def summarize_payloads(payloads: list[tuple]) -> dict:
    type_counts = Counter(payload[0] for payload in payloads if payload)
    unique_chapters = []
    seen = set()
    for payload in payloads:
        for chapter in _payload_chapters(payload):
            if chapter not in seen:
                seen.add(chapter)
                unique_chapters.append(chapter)
    return {
        "task_count": len(payloads),
        "chapter_count": len(unique_chapters),
        "task_types": dict(sorted(type_counts.items())),
        "chapters": unique_chapters,
    }


def _apply_mode_overrides(settings: dict, mode: str | None, args) -> None:
    mode = (mode or "saved").strip().lower()
    if mode == "saved":
        return
    if mode == "single":
        settings.update({
            "use_batching": False,
            "chunking": False,
            "sequential_translation": False,
        })
    elif mode == "batch":
        settings.update({
            "use_batching": True,
            "chunking": False,
            "sequential_translation": False,
        })
    elif mode == "chunk":
        settings.update({
            "use_batching": False,
            "chunking": True,
            "sequential_translation": False,
        })
    elif mode == "sequential":
        settings.update({
            "use_batching": False,
            "chunking": False,
            "sequential_translation": True,
            "sequential_translation_splits": int(getattr(args, "splits", 1) or 1),
        })
    else:
        raise CliError(f"Unsupported task mode: {mode}")


def _provider_models(api_config, provider_id: str) -> dict:
    api_config.ensure_dynamic_provider_models(provider_id)
    provider = api_config.api_providers().get(provider_id, {})
    models = provider.get("models", {})
    return models if isinstance(models, dict) else {}


def _resolve_provider(api_config, saved_settings: dict, provider_arg: str | None) -> str:
    providers = api_config.api_providers()
    provider_id = str(provider_arg or saved_settings.get("provider") or "").strip()
    if provider_id and provider_id in providers:
        return provider_id
    if provider_id:
        for candidate_id, provider in providers.items():
            if str(provider.get("display_name") or "").strip() == provider_id:
                return candidate_id
        raise CliError(f"Unknown provider: {provider_id}", payload={"available_providers": sorted(providers)})
    if "gemini" in providers:
        return "gemini"
    visible = [pid for pid, cfg in providers.items() if cfg.get("visible", True)]
    return visible[0] if visible else next(iter(providers))


def _resolve_model(api_config, provider_id: str, saved_settings: dict, model_arg: str | None) -> tuple[str, dict]:
    models_for_provider = _provider_models(api_config, provider_id)
    all_models = api_config.all_models()
    explicit = str(model_arg or "").strip()
    saved = str(saved_settings.get("model") or "").strip()

    for model_name in [explicit, saved, api_config.default_model_name()]:
        if not model_name:
            continue
        model_config = all_models.get(model_name)
        if model_config and str(model_config.get("provider") or provider_id) == provider_id:
            return model_name, model_config
        if model_name in models_for_provider:
            cfg = dict(models_for_provider[model_name] or {})
            cfg.setdefault("provider", provider_id)
            return model_name, cfg

    if models_for_provider:
        model_name, model_config = next(iter(models_for_provider.items()))
        cfg = dict(model_config or {})
        cfg.setdefault("provider", provider_id)
        return model_name, cfg

    raise CliError(f"Provider has no models: {provider_id}")


def _read_api_key_file(path: str | None) -> list[str]:
    if not path:
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip() and not line.lstrip().startswith("#")]
    except FileNotFoundError:
        raise CliError(f"API key file not found: {path}")


def _configured_provider_keys(settings_manager, provider_id: str) -> list[str]:
    key_statuses = settings_manager.load_key_statuses()
    keys = [
        item.get("key")
        for item in key_statuses
        if isinstance(item, dict) and item.get("provider") == provider_id and item.get("key")
    ]
    return list(dict.fromkeys(keys))


def _resolve_api_keys(api_config, settings_manager, provider_id: str, saved_settings: dict, args) -> list[str]:
    if not api_config.provider_requires_api_key(provider_id):
        placeholder = api_config.provider_placeholder_api_key(provider_id)
        return [placeholder] if placeholder else []

    keys = []
    keys.extend(getattr(args, "api_key", None) or [])
    keys.extend(_read_api_key_file(getattr(args, "api_key_file", None)))
    keys = [str(key).strip() for key in keys if str(key).strip()]
    if keys:
        return list(dict.fromkeys(keys))

    active_by_provider = saved_settings.get("active_keys_by_provider")
    if isinstance(active_by_provider, dict):
        active = active_by_provider.get(provider_id)
        if isinstance(active, (list, tuple, set)):
            keys = [str(key).strip() for key in active if str(key).strip()]

    if getattr(args, "all_keys", False) or not keys:
        keys = _configured_provider_keys(settings_manager, provider_id)

    if not keys:
        raise CliError(
            f"No API keys available for provider: {provider_id}",
            payload={"hint": "Pass --api-key/--api-key-file or configure keys in the app."},
        )
    return list(dict.fromkeys(keys))


def build_session_settings(settings_manager, project_manager, chapters: list[str], args) -> dict:
    api_config = _ensure_api_config_initialized()
    saved_settings = settings_manager.load_full_session_settings() or {}
    if not isinstance(saved_settings, dict):
        saved_settings = {}

    provider_id = _resolve_provider(api_config, saved_settings, getattr(args, "provider", None))
    model_name, model_config = _resolve_model(api_config, provider_id, saved_settings, getattr(args, "model", None))
    api_keys = _resolve_api_keys(api_config, settings_manager, provider_id, saved_settings, args)

    prompt_text = _load_text_file(getattr(args, "prompt_file", None))
    if prompt_text is None:
        prompt_text = saved_settings.get("custom_prompt") or settings_manager.get_custom_prompt() or api_config.default_prompt()

    project_folder = _abs_path(getattr(args, "project", None))
    epub_path = _abs_path(getattr(args, "epub", None))
    glossary = load_project_glossary(project_folder, getattr(args, "glossary", None))

    settings = dict(saved_settings)
    settings.update({
        "provider": provider_id,
        "model": model_name,
        "model_config": model_config,
        "file_path": epub_path,
        "output_folder": project_folder,
        "api_keys": api_keys,
        "full_glossary_data": glossary,
        "custom_prompt": prompt_text,
        "auto_translation": {"enabled": False},
        "auto_start": True,
        "project_manager": project_manager,
        "use_batching": bool(saved_settings.get("use_batching", False)),
        "chunking": bool(saved_settings.get("chunking", False)),
        "chunk_on_error": bool(saved_settings.get("chunk_on_error", False)),
        "sequential_translation": bool(saved_settings.get("sequential_translation", False)),
        "sequential_translation_splits": int(saved_settings.get("sequential_translation_splits", 1) or 1),
        "task_size_limit": int(saved_settings.get("task_size_limit", 30000) or 30000),
        "dynamic_glossary": bool(saved_settings.get("dynamic_glossary", True)),
        "use_jieba": bool(saved_settings.get("use_jieba", False)),
        "segment_cjk_text": bool(saved_settings.get("segment_cjk_text", False)),
        "fuzzy_threshold": int(saved_settings.get("fuzzy_threshold", 100) or 100),
        "rpm_limit": int(getattr(args, "rpm", None) or saved_settings.get("rpm_limit", model_config.get("rpm", 10)) or 10),
        "rpd_limit": int(saved_settings.get("rpd_limit", 0) or 0),
        "temperature": float(getattr(args, "temperature", None) if getattr(args, "temperature", None) is not None else saved_settings.get("temperature", 1.0)),
        "temperature_override_enabled": bool(getattr(args, "temperature", None) is not None or saved_settings.get("temperature_override_enabled", False)),
        "use_system_instruction": bool(saved_settings.get("use_system_instruction", False)),
        "system_instruction": saved_settings.get("system_instruction"),
        "thinking_enabled": bool(saved_settings.get("thinking_enabled", False)),
        "thinking_budget": saved_settings.get("thinking_budget"),
        "thinking_level": saved_settings.get("thinking_level"),
        "force_accept": bool(getattr(args, "force_accept", False) or saved_settings.get("force_accept", False)),
        "use_json_epub_pipeline": bool(getattr(args, "json_epub", False) or saved_settings.get("use_json_epub_pipeline", False)),
        "use_prettify": bool(saved_settings.get("use_prettify", False)),
        "max_concurrent_requests": saved_settings.get("max_concurrent_requests"),
        "model_id": model_config.get("id"),
    })

    _apply_mode_overrides(settings, getattr(args, "mode", None), args)
    if getattr(args, "task_size", None):
        settings["task_size_limit"] = int(args.task_size)
        settings["task_size_limit_user_defined"] = True

    provider_limit = api_config.provider_max_instances(provider_id)
    requested_workers = getattr(args, "workers", None) or saved_settings.get("num_instances") or len(api_keys)
    try:
        requested_workers = int(requested_workers)
    except (TypeError, ValueError):
        requested_workers = 1
    max_workers = len(api_keys)
    if provider_limit:
        max_workers = min(max_workers, provider_limit)
    settings["num_instances"] = max(1, min(max_workers, requested_workers))

    if settings.get("sequential_translation"):
        settings["sequential_chapter_order"] = get_epub_chapters(epub_path)
        chapter_chains = _build_sequential_chapter_chains(
            chapters,
            settings.get("sequential_translation_splits", 1),
        )
        if chapter_chains:
            settings["sequential_translation_splits"] = len(chapter_chains)
        settings["sequential_chain_starts"] = [chain[0] for chain in chapter_chains if chain]

    settings_override = _load_json_file(getattr(args, "settings_json", None), default=None)
    if isinstance(settings_override, dict):
        settings.update(settings_override)
        if "model_config" not in settings_override:
            settings["model_config"] = api_config.all_models().get(settings.get("model"), settings["model_config"])
        settings["model_id"] = (settings.get("model_config") or {}).get("id")

    return settings


def build_task_plan(epub_path: str, chapters: list[str], settings: dict, project_manager=None, *, sizes=None) -> TaskPlan:
    from .utils.glossary_tools import TaskPreparer

    if sizes is None:
        sizes = _chapter_sizes(epub_path, chapters, project_manager)
    preparer = TaskPreparer(settings, sizes)
    if settings.get("sequential_translation"):
        chapter_chains = _build_sequential_chapter_chains(
            chapters,
            settings.get("sequential_translation_splits", 1),
        )
        task_chains = [preparer.prepare_tasks(chain) for chain in chapter_chains if chain]
        payloads = [payload for chain in task_chains for payload in chain]
    else:
        task_chains = []
        payloads = preparer.prepare_tasks(chapters)

    summary = summarize_payloads(payloads)
    summary.update({
        "sequential": bool(settings.get("sequential_translation")),
        "chain_count": len(task_chains),
        "total_source_chars": sum(sizes.values()),
    })
    return TaskPlan(chapters=chapters, payloads=payloads, task_chains=task_chains, settings=settings, summary=summary)


def _safe_settings_for_output(settings: dict) -> dict:
    hidden = dict(settings)
    if hidden.get("api_keys"):
        hidden["api_keys"] = [f"...{str(key)[-4:]}" for key in hidden.get("api_keys", [])]
    hidden.pop("project_manager", None)
    if hidden.get("custom_prompt"):
        hidden["custom_prompt_chars"] = len(str(hidden.pop("custom_prompt")))
    if hidden.get("full_glossary_data"):
        hidden["glossary_terms"] = len(hidden.pop("full_glossary_data"))
    return hidden


def _queue_status_counts(task_manager) -> dict[str, int]:
    counts = {"pending": 0, "in_progress": 0, "failed": 0, "completed": 0, "held": 0}
    try:
        with task_manager._get_read_only_conn() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS count FROM tasks GROUP BY status").fetchall()
        for row in rows:
            counts[str(row["status"])] = int(row["count"])
    except Exception:
        pass
    return counts


class CliSessionObserver:
    def __init__(self, app, *, verbose: bool = False, timeout_sec: int | None = None):
        from PyQt6 import QtCore

        self.app = app
        self.QtCore = QtCore
        self.verbose = verbose
        self.timeout_sec = timeout_sec
        self.started_at = time.time()
        self.session_id = None
        self.finished = False
        self.timed_out = False
        self.reason = None
        self.task_events = []
        self.event_counts = Counter()
        self.logs = []
        app.event_bus.event_posted.connect(self.on_event)
        if timeout_sec:
            QtCore.QTimer.singleShot(int(timeout_sec * 1000), self.on_timeout)

    def on_event(self, event: dict):
        event_name = event.get("event")
        self.event_counts[event_name] += 1
        data = event.get("data", {}) if isinstance(event.get("data"), dict) else {}

        if event_name == "log_message":
            message = str(data.get("message") or "")
            if message:
                self.logs.append(message)
                if self.verbose:
                    print(message, file=sys.stderr)
            return

        if event_name == "session_started":
            self.session_id = data.get("session_id") or event.get("session_id")
            return

        if event_name == "task_finished":
            task_info = data.get("task_info")
            task_payload = None
            if isinstance(task_info, (tuple, list)) and len(task_info) >= 2:
                task_payload = task_info[1]
            self.task_events.append({
                "success": bool(data.get("success")),
                "error_type": data.get("error_type"),
                "message": data.get("message"),
                "task_type": task_payload[0] if task_payload else None,
                "chapters": _payload_chapters(tuple(task_payload)) if task_payload else [],
            })
            return

        if event_name == "session_finished":
            self.finished = True
            self.reason = data.get("reason") or "session_finished"
            self.QtCore.QTimer.singleShot(750, self.app.quit)

    def on_timeout(self):
        if self.finished:
            return
        self.timed_out = True
        self.reason = f"timeout after {self.timeout_sec}s"
        try:
            self.app.event_bus.event_posted.emit({
                "event": "manual_stop_requested",
                "source": "cli",
                "data": {"reason": self.reason},
            })
        finally:
            self.QtCore.QTimer.singleShot(5000, self.app.quit)

    def result_payload(self, task_manager) -> dict:
        counts = _queue_status_counts(task_manager)
        return {
            "finished": self.finished,
            "timed_out": self.timed_out,
            "reason": self.reason,
            "session_id": self.session_id,
            "elapsed_sec": round(time.time() - self.started_at, 3),
            "queue": counts,
            "task_events": {
                "total": len(self.task_events),
                "success": sum(1 for event in self.task_events if event.get("success")),
                "failed": sum(1 for event in self.task_events if not event.get("success")),
            },
            "event_counts": dict(sorted(self.event_counts.items())),
            "recent_logs": self.logs[-20:],
        }


class HeadlessRuntime:
    def __init__(self):
        self.app = None
        self.app_main = None

    def bootstrap(self, *, include_engine: bool):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import main as app_main

        self.app_main = app_main
        app_main.prepare_console_streams()
        app_main.os_patch.PatientLock.register_vip_thread(threading.get_ident())

        app = app_main.ApplicationWithContext(["translator-cli"])
        self.app = app

        if sys.platform == "win32":
            app_main.asyncio.set_event_loop_policy(app_main.asyncio.WindowsSelectorEventLoopPolicy())

        app_main.os_patch.apply()
        app_main.api_config.initialize_configs()
        app.event_bus = app_main.EventBus()
        app.initialize_managers()
        app.settings_manager = app.get_settings_manager()
        app.global_version = getattr(app_main, "APP_VERSION", "")

        if include_engine:
            app_main.initialize_global_resources(app)
            app.task_manager = app_main.ChapterQueueManager(event_bus=app.event_bus)
            app.proxy_controller = app_main.GlobalProxyController(app.event_bus)
            app.settings_manager.load_proxy_settings()
            temp_folder = os.path.join(os.path.expanduser("~"), ".epub_translator_temp")
            os.makedirs(temp_folder, exist_ok=True)
            app.context_manager = app_main.ContextManager(temp_folder)
            app.server_manager = app_main.ServerManager(app.event_bus)
            app.engine = app_main.TranslationEngine(task_manager=app.task_manager)
            app.engine_thread = app_main.QtCore.QThread(app)
            app.engine.moveToThread(app.engine_thread)
            app.engine_thread.finished.connect(app.engine.deleteLater)
            app.engine_thread.start()
            app_main.QtCore.QMetaObject.invokeMethod(
                app.engine,
                "log_thread_identity",
                app_main.QtCore.Qt.ConnectionType.QueuedConnection,
            )

        return app

    def shutdown(self):
        if not self.app:
            return
        app = self.app
        app_main = self.app_main
        try:
            if hasattr(app, "settings_manager") and app.settings_manager:
                app.settings_manager.flush()
        except Exception:
            pass
        if app_main and hasattr(app, "engine_thread") and app.engine_thread.isRunning():
            try:
                app_main.QtCore.QMetaObject.invokeMethod(
                    app.engine,
                    "cleanup",
                    app_main.QtCore.Qt.ConnectionType.BlockingQueuedConnection,
                )
            except Exception:
                pass
            app.engine_thread.quit()
            app.engine_thread.wait(10000)


def _project_manager(project_folder: str):
    from .utils.project_manager import TranslationProjectManager

    project_folder = _abs_path(project_folder)
    os.makedirs(project_folder, exist_ok=True)
    return TranslationProjectManager(project_folder)


def command_status(args) -> dict:
    runtime = HeadlessRuntime()
    app = runtime.bootstrap(include_engine=False)
    api_config = _ensure_api_config_initialized()
    settings = app.settings_manager.load_full_session_settings() or {}
    providers = {}
    key_statuses = app.settings_manager.load_key_statuses()
    keys_by_provider = Counter(
        item.get("provider")
        for item in key_statuses
        if isinstance(item, dict) and item.get("provider")
    )
    for provider_id, provider in api_config.api_providers().items():
        models = provider.get("models", {})
        providers[provider_id] = {
            "display_name": provider.get("display_name") or provider_id,
            "visible": bool(provider.get("visible", True)),
            "requires_api_key": api_config.provider_requires_api_key(provider_id),
            "configured_keys": int(keys_by_provider.get(provider_id, 0)),
            "models": list(models.keys()) if isinstance(models, dict) else [],
            "file_suffix": provider.get("file_suffix"),
        }

    payload = {
        "ok": True,
        "settings_file": app.settings_manager.config_file,
        "saved_provider": settings.get("provider"),
        "saved_model": settings.get("model"),
        "providers": providers,
        "project_history": app.settings_manager.load_project_history(),
    }

    if getattr(args, "project", None):
        pm = _project_manager(args.project)
        project_map = pm.get_full_map()
        payload["project"] = {
            "path": _abs_path(args.project),
            "mapped_chapters": len(project_map),
            "glossary_terms": len(load_project_glossary(_abs_path(args.project))),
        }
    if getattr(args, "epub", None):
        payload["epub"] = {
            "path": _abs_path(args.epub),
            "chapters": len(get_epub_chapters(args.epub)),
        }
    runtime.shutdown()
    return payload


def command_plan(args) -> dict:
    runtime = HeadlessRuntime()
    app = runtime.bootstrap(include_engine=False)
    project_folder = _abs_path(args.project)
    epub_path = _abs_path(args.epub)
    pm = _project_manager(project_folder)
    chapters = select_chapters(
        epub_path,
        pm,
        mode=args.chapters,
        patterns=args.chapter or [],
        offset=args.offset,
        limit=args.limit,
    )
    settings = build_session_settings(app.settings_manager, pm, chapters, args)
    plan = build_task_plan(epub_path, chapters, settings, pm)
    payload = {
        "ok": True,
        "epub": epub_path,
        "project": project_folder,
        "plan": plan.summary,
        "settings": _safe_settings_for_output(settings),
    }
    runtime.shutdown()
    return payload


def command_translate(args) -> dict:
    runtime = HeadlessRuntime()
    app = runtime.bootstrap(include_engine=True)
    project_folder = _abs_path(args.project)
    epub_path = _abs_path(args.epub)
    pm = _project_manager(project_folder)
    chapters = select_chapters(
        epub_path,
        pm,
        mode=args.chapters,
        patterns=args.chapter or [],
        offset=args.offset,
        limit=args.limit,
    )
    settings = build_session_settings(app.settings_manager, pm, chapters, args)
    plan = build_task_plan(epub_path, chapters, settings, pm)

    if not plan.payloads:
        runtime.shutdown()
        return {
            "ok": True,
            "status": "no_tasks",
            "epub": epub_path,
            "project": project_folder,
            "plan": plan.summary,
        }

    if plan.task_chains:
        app.task_manager.set_pending_task_chains(plan.task_chains)
    else:
        app.task_manager.set_pending_tasks(plan.payloads)

    observer = CliSessionObserver(
        app,
        verbose=bool(args.verbose),
        timeout_sec=args.timeout,
    )

    def start_session():
        app.event_bus.event_posted.emit({
            "event": "start_session_requested",
            "source": "cli",
            "data": {"settings": settings},
        })

    app.event_bus.set_data("cli_session_active", True)
    runtime.app_main.QtCore.QTimer.singleShot(0, start_session)
    app.exec()
    app.event_bus.pop_data("cli_session_active", None)

    result = observer.result_payload(app.task_manager)
    payload = {
        "ok": bool(result["finished"] and not result["timed_out"]),
        "status": "finished" if result["finished"] else "stopped",
        "epub": epub_path,
        "project": project_folder,
        "plan": plan.summary,
        "result": result,
    }
    runtime.shutdown()
    return payload


def _choose_translation_rel_path(versions: dict, suffix: str | None = None) -> str | None:
    if not isinstance(versions, dict) or not versions:
        return None
    if suffix is not None:
        return versions.get(suffix)
    for preferred_suffix in ("_validated.html", ""):
        if versions.get(preferred_suffix):
            return versions[preferred_suffix]
    for version_suffix, rel_path in versions.items():
        if version_suffix != "filtered" and rel_path:
            return rel_path
    return next(iter(versions.values()), None)


def _resolve_build_suffix(args) -> str | None:
    if getattr(args, "suffix", None):
        return args.suffix
    if getattr(args, "provider", None):
        api_config = _ensure_api_config_initialized()
        provider = api_config.api_providers().get(args.provider)
        if not provider:
            raise CliError(f"Unknown provider: {args.provider}")
        return provider.get("file_suffix")
    return None


def command_build_epub(args) -> dict:
    from .utils.epub_tools import EpubUpdater

    project_folder = _abs_path(args.project)
    epub_path = _abs_path(args.epub)
    output_path = _abs_path(args.output) if args.output else str(Path(epub_path).with_name(f"{Path(epub_path).stem}_translated.epub"))
    pm = _project_manager(project_folder)
    suffix = _resolve_build_suffix(args)
    chapters = select_chapters(
        epub_path,
        pm,
        mode="all",
        patterns=args.chapter or [],
        offset=args.offset,
        limit=args.limit,
    )

    updater = EpubUpdater(epub_path)
    selected = []
    missing = []
    for chapter in chapters:
        versions = pm.get_versions_for_original(chapter)
        rel_path = _choose_translation_rel_path(versions, suffix)
        if not rel_path:
            missing.append(chapter)
            continue
        full_path = os.path.join(project_folder, rel_path.replace("/", os.sep))
        if not os.path.exists(full_path):
            missing.append(chapter)
            continue
        updater.add_replacement(chapter, full_path)
        selected.append({"chapter": chapter, "file": full_path})

    if args.strict and missing:
        raise CliError(
            "Not all chapters have selected translated files.",
            payload={"missing": missing[:50], "missing_count": len(missing)},
        )
    if not selected:
        raise CliError("No translated chapters found for EPUB build.")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    updater.update_and_save(output_path)
    return {
        "ok": True,
        "epub": epub_path,
        "project": project_folder,
        "output": output_path,
        "suffix": suffix,
        "replaced_count": len(selected),
        "missing_count": len(missing),
        "missing": missing[:50],
    }


def _source_stem(rel_path: str) -> str:
    """Strip directory, extension, and _translated_*/_reviewed/_realigned suffixes."""
    base = os.path.basename(str(rel_path).replace("\\", "/"))
    stem, _ = os.path.splitext(base)
    return re.sub(r"_(?:translated|reviewed|realigned)(?:_.*)?$", "", stem, flags=re.I)


def _source_rel_stem(rel_path: str) -> str:
    norm = str(rel_path).replace("\\", "/")
    dirname = os.path.dirname(norm)
    stem = _source_stem(norm)
    return f"{dirname}/{stem}" if dirname else stem


def _strip_html_for_term_search(raw_html: str) -> str:
    """Extract visible text from HTML/XHTML for recurrence counting."""
    text = re.sub(r"<(?:style|script)\b[^>]*>.*?</(?:style|script)>", " ", raw_html, flags=re.S | re.I)
    text = re.sub(
        r"</(?:p|div|h[1-6]|li|tr|blockquote|section|title)\b[^>]*>|<br\b[^>]*/?>",
        " ",
        text,
        flags=re.I,
    )
    text = html_lib.unescape(re.sub(r"<[^>]+>", "", text))
    return re.sub(r"\s+", " ", text)


def _chapter_order_key(rel_path: str) -> tuple:
    """Sort chapters the way the book reads: numerically when the file name
    carries a chapter number, alphabetically otherwise."""
    name = os.path.basename(str(rel_path))
    digits = re.findall(r"\d+", _source_stem(name))
    if digits:
        return (0, int(digits[-1]), name)
    return (1, 0, name)


def _chapter_number(rel_path: str) -> int | None:
    digits = re.findall(r"\d+", _source_stem(rel_path))
    return int(digits[-1]) if digits else None


def _count_terms_ahead(epub_path: str, terms: list[str], processed: list[str],
                       limit: int = 0) -> dict[str, dict]:
    """Count occurrences of each term in the chapters that come AFTER the
    processed ones.

    This is the mechanical answer to "will this term come back?" — the model
    only ever sees the current package, so recurrence cannot be judged from
    the prompt. Here the rest of the source book is actually scanned.
    """
    if not terms:
        return {}

    processed_set = {str(p).replace("\\", "/") for p in processed}
    processed_rel_stems = {_source_rel_stem(p) for p in processed_set}
    processed_flat_stems = {_source_stem(p) for p in processed_set if "/" not in p}
    numbers = [n for n in (_chapter_number(p) for p in processed_set) if n is not None]
    last_processed = max(numbers) if numbers else None

    with zipfile.ZipFile(epub_path) as zf:
        candidates = [
            n for n in zf.namelist()
            if n.lower().endswith((".xhtml", ".html", ".htm"))
        ]
        candidates.sort(key=_chapter_order_key)

        ahead = []
        for name in candidates:
            norm_name = name.replace("\\", "/")
            if (
                norm_name in processed_set
                or _source_rel_stem(norm_name) in processed_rel_stems
                or _source_stem(norm_name) in processed_flat_stems
            ):
                continue
            num = _chapter_number(name)
            if last_processed is not None:
                if num is None or num <= last_processed:
                    continue
            ahead.append(name)
        if limit and limit > 0:
            ahead = ahead[:limit]

        stats = {t: {"count": 0, "chapters": []} for t in terms}
        for name in ahead:
            try:
                raw = zf.read(name).decode("utf-8", "replace")
            except Exception:
                continue
            plain = _strip_html_for_term_search(raw)
            for term in terms:
                hits = plain.count(term)
                if hits:
                    stats[term]["count"] += hits
                    stats[term]["chapters"].append(os.path.basename(name))

    for term in stats:
        stats[term]["scanned_chapters"] = len(ahead)
    return stats


def _glossary_entries_as_list(glossary: dict) -> list:
    """Convert the {original: {rus, note}} shape into the list shape the
    glossary engine expects for initial_glossary_list."""
    out = []
    for original, entry in (glossary or {}).items():
        if not original:
            continue
        out.append({
            "original": str(original),
            "rus": str((entry or {}).get("rus") or ""),
            "note": str((entry or {}).get("note") or ""),
        })
    return out


def _term_key(term: str | None) -> str:
    """Нормализованный ключ термина: схлопнутые пробелы, нижний регистр."""
    return " ".join(str(term or "").split()).lower()


def _term_variants(term: str | None) -> set:
    """Ключи, под которыми один и тот же термин может уже стоять в глоссарии.

    Оригинал приходит то в единственном, то во множественном числе:
    «Remembrance» в 290-й против записи «Remembrances → Воспоминания» от 29.09.
    Точное сравнение ключей этого не видит, и harvest молча добавлял вторую
    статью с другим переводом («Припоминание»), после чего модель писала уже её.
    """
    key = _term_key(term)
    if not key:
        return set()
    out = {key}
    base = key
    if base.endswith("'s"):
        base = base[:-2]
        out.add(base)
    elif base.endswith("'"):
        base = base[:-1]
        out.add(base)
    if base.endswith("ies") and len(base) > 4:
        out.add(base[:-3] + "y")
    if base.endswith("es") and len(base) > 3:
        out.add(base[:-2])
    if base.endswith("s") and not base.endswith("ss") and len(base) > 3:
        out.add(base[:-1])
    return out


def _merge_into_authoritative(path: str, new_terms: list) -> dict:
    """Supplement-merge new terms into the authoritative glossary JSON.

    Existing entries always win: this file carries hand-made decisions and the
    generator must never silently overwrite them. Returns merge stats.
    """
    existing = _load_json_file(path, default=[])
    # Глоссарии живут в двух форматах: список записей и словарь {оригинал: запись}
    # (registry.json проекта pow — именно словарь). Приводим словарь к списку,
    # сохраняя его же схему записей; молча писать «плоский» список поверх словаря нельзя.
    was_dict = isinstance(existing, dict)
    if was_dict:
        dict_entries = existing
        existing = []
        for original, entry in dict_entries.items():
            if isinstance(entry, dict):
                existing.append({**entry, "original": str(entry.get("original") or entry.get("key") or original)})
            else:
                existing.append({"original": str(original), "rus": str(entry or "")})
    if not isinstance(existing, list):
        raise CliError(f"Authoritative glossary must be a JSON list or object: {path}")

    known = {}
    variant_index = {}
    for e in existing:
        if not isinstance(e, dict) or not e.get("original"):
            continue
        known[_term_key(e.get("original"))] = e
        for v in _term_variants(e.get("original")):
            variant_index.setdefault(v, e)

    added, conflicts = [], []
    for term in new_terms:
        if not isinstance(term, dict):
            continue
        original = str(term.get("original") or "").strip()
        key = _term_key(original)
        if not original or not key:
            continue
        # Сверка не только по точному ключу, но и по числовым/притяжательным
        # вариантам: иначе «Remembrance» проходил мимо записи «Remembrances»
        # и harvest добавлял вторую статью с другим переводом.
        seen = None
        for v in _term_variants(original):
            seen = known.get(v) or variant_index.get(v)
            if seen is not None:
                break
        if seen is not None:
            existing_key = _term_key(seen.get("original"))
            existing_rus = str(seen.get("rus") or "").strip()
            new_rus = str(term.get("rus") or "").strip()
            if existing_rus and new_rus and _term_key(existing_rus) != _term_key(new_rus):
                conflicts.append({
                    "original": original,
                    "rus": new_rus,
                    "existing_original": str(seen.get("original") or ""),
                    "existing_rus": existing_rus,
                    "reason": "variant_collision" if existing_key != key else "same_key_other_rus",
                })
            continue
        entry = {
            "original": original,
            "rus": str(term.get("rus") or ""),
            "note": str(term.get("note") or ""),
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        added.append(entry)
        known[key] = entry
        for v in _term_variants(original):
            variant_index.setdefault(v, entry)

    if added:
        backup = f"{path}.bak-glossary-{int(time.time())}"
        shutil.copy2(path, backup)
        merged = existing + added
        if was_dict:
            # Возвращаем исходный формат словаря: {оригинал: запись}.
            merged = {str(e.get("original") or e.get("key")): {k: v for k, v in e.items() if k != "original"}
                      for e in merged}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(merged, fh, ensure_ascii=False, indent=2)
    else:
        backup = None

    return {
        "existing": len(existing),
        "added": len(added),
        "added_count": len(added),
        "total": len(existing) + len(added),
        "backup": backup,
        "added_terms": added,
        "conflicts": conflicts,
        "conflict_count": len(conflicts),
    }


def command_glossary(args) -> dict:
    """Extract new glossary terms from chapters using the program's own
    glossary engine (glossary_batch_task), then optionally supplement the
    authoritative glossary file.

    This reuses the existing engine rather than reimplementing extraction:
    the same GlossaryBatchProcessor, prompt builder and SQLite store the GUI
    uses. The CLI only had no entry point for it.
    """
    translation = _abs_path(getattr(args, 'translation_epub', None))
    dry_run = getattr(args, 'dry_run', False)
    if not translation and (dry_run or getattr(args, 'translation_task_file', None)):
        raise CliError('--dry-run and --translation-task-file require --translation-epub')
    project_folder = _abs_path(args.project)
    epub_path = _abs_path(args.epub)
    pairs = None
    report = {}
    if translation:
        from .glossary_pairs import numbered_chapters, prepare_pairs, translation_prompt
        if args.mode not in ('single', 'batch', 'saved') or args.merge_mode != 'supplement':
            raise CliError('Paired glossary requires single/batch and supplement')
        # In paired mode the second EPUB determines which translations exist.
        selected = select_chapters(epub_path, mode='all', patterns=args.chapter or [])
        chapters = numbered_chapters(selected)[max(0, args.offset or 0):]
        if args.limit is not None:
            chapters = chapters[:max(0, args.limit)]
        pairs = prepare_pairs(epub_path, chapters, translation, get_epub_chapters(translation))
        chapters = list(pairs.members)
        report = pairs.report()
        if not chapters:
            return dict(report, ok=False, status='no_pairs', error='Нет пар оригинал + перевод')
        gen_prompt = translation_prompt(args.glossary_prompt_file,
                                        False if getattr(args, 'no_admission_file', False) else args.admission_file,
                                        args.translation_task_file)
        report['prompt_chars'] = len(gen_prompt)
        if args.export_to:
            target = Path(_abs_path(args.export_to))
            if target.exists():
                if not isinstance(_load_json_file(target), (list, dict)):
                    raise CliError('Invalid registry format')
                if not args.glossary:
                    args.glossary = str(target)
            elif not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('x', encoding='utf-8') as handle:
                    handle.write('{}\n')
        paired_settings = dict(file_path=epub_path, use_batching=args.mode == 'batch',
                               sequential_translation=False, chunking=False,
                               task_size_limit=args.task_size or 20000)
        plan = build_task_plan(epub_path, chapters, paired_settings, sizes=pairs.sizes)
        if dry_run:
            return dict(report, ok=True, status='planned', tasks=len(plan.payloads), plan=plan.summary)

    runtime = HeadlessRuntime()
    app = runtime.bootstrap(include_engine=True)
    try:
        pm = _project_manager(project_folder)
        if not pairs:
            chapters = select_chapters(epub_path, pm, mode=args.chapters, patterns=args.chapter or [],
                                       offset=args.offset, limit=args.limit)
            if not chapters:
                runtime.shutdown()
                return {"ok": True, "status": "no_chapters", "epub": epub_path}
        settings = build_session_settings(app.settings_manager, pm, chapters, args)
        if pairs:
            settings.update(paired_settings, glossary_translation_epub=translation,
                            glossary_translation_members=pairs.members)
        else:
            gen_prompt = _load_text_file(getattr(args, 'glossary_prompt_file', None))
            if gen_prompt is None:
                gen_prompt = _ensure_api_config_initialized().default_glossary_prompt()
            if not gen_prompt:
                raise CliError('No glossary generation prompt available.')
            admission = _load_text_file(getattr(args, 'admission_file', None))
            if admission:
                gen_prompt = f"{gen_prompt.rstrip()}\n\n{admission.strip()}\n"
            plan = build_task_plan(epub_path, chapters, settings, pm)

        merge_mode = args.merge_mode or "supplement"
        settings.update({
            "glossary_generation_prompt": gen_prompt,
            "glossary_merge_mode": merge_mode,
            "initial_glossary_list": _glossary_entries_as_list(
                settings.get("full_glossary_data") or {}),
            "new_terms_limit": int(args.new_terms_limit or 0),
            "send_notes_in_sequence": True,
        })

        if not plan.payloads:
            runtime.shutdown()
            return {"ok": True, "status": "no_tasks", "epub": epub_path,
                    "plan": plan.summary}

        # Rewrite translation payloads into glossary tasks, exactly as the GUI
        # does in ai_generation.py.
        glossary_tasks = []
        for payload in plan.payloads:
            task_type = payload[0]
            if task_type == "epub":
                glossary_tasks.append(
                    ("glossary_batch_task", payload[1], (payload[2],), {}))
            elif task_type == "epub_batch":
                glossary_tasks.append(
                    ("glossary_batch_task", payload[1], payload[2], {}))
        if not glossary_tasks:
            runtime.shutdown()
            return {"ok": False, "status": "unsupported_task_shape",
                    "detail": sorted({p[0] for p in plan.payloads})}

        app.task_manager.set_pending_tasks(glossary_tasks)

        observer = CliSessionObserver(
            app, verbose=bool(args.verbose), timeout_sec=args.timeout)

        def start_session():
            app.event_bus.event_posted.emit({
                "event": "start_session_requested",
                "source": "cli",
                "data": {"settings": settings},
            })

        app.event_bus.set_data("cli_session_active", True)
        runtime.app_main.QtCore.QTimer.singleShot(0, start_session)
        app.exec()
        app.event_bus.pop_data("cli_session_active", None)

        result = observer.result_payload(app.task_manager)

        # Terms landed in the project SQLite store; read them back.
        try:
            produced = app.task_manager.fetch_and_clean_glossary(mode=merge_mode)
        except Exception as exc:
            produced = []
            result["glossary_read_error"] = str(exc)

        known_before = {
            str(k).strip().lower()
            for k in (settings.get("full_glossary_data") or {})
        }
        fresh = [t for t in produced
                 if str(t.get("original", "")).strip().lower() not in known_before]

        # --- Recurrence gate, measured against the rest of the book ---------
        # The model only ever sees the current package, so it cannot know
        # whether a term comes back. Scan the following chapters and keep only
        # terms that actually reappear.
        min_ahead = int(getattr(args, "min_ahead", 0) or 0)
        ahead_stats = {}
        accepted, rejected = fresh, []
        if min_ahead > 0 and fresh:
            originals = [str(t.get("original") or "").strip()
                         for t in fresh if t.get("original")]
            ahead_stats = _count_terms_ahead(
                epub_path, originals, chapters,
                limit=int(getattr(args, "ahead_limit", 0) or 0),
            )
            accepted, rejected = [], []
            for term in fresh:
                original = str(term.get("original") or "").strip()
                stat = ahead_stats.get(original, {})
                hits = int(stat.get("count", 0))
                term["ahead_count"] = hits
                term["ahead_chapters"] = stat.get("chapters", [])[:8]
                (accepted if hits >= min_ahead else rejected).append(term)

        payload = {
            "ok": bool(result["finished"] and not result["timed_out"]),
            "status": "finished" if result["finished"] else "stopped",
            "epub": epub_path,
            "project": project_folder,
            "merge_mode": merge_mode,
            "chapters": len(chapters),
            "tasks": len(glossary_tasks),
            "terms_in_store": len(produced),
            "new_terms": len(fresh),
            "min_ahead": min_ahead,
            "scanned_ahead": (next(iter(ahead_stats.values()), {})
                              .get("scanned_chapters", 0) if ahead_stats else 0),
            "accepted": len(accepted),
            "rejected": len(rejected),
            "terms": accepted,
            "rejected_terms": rejected,
            "plan": plan.summary,
            "result": result,
        }

        export_to = getattr(args, "export_to", None)
        if pairs:
            payload.update(report)
            queue = result['queue']
            if (not payload['ok'] or 'glossary_read_error' in result or
                    queue.get('completed', 0) < len(glossary_tasks) or
                    any(queue.get(k) for k in ('failed', 'pending', 'held', 'in_progress'))):
                runtime.shutdown()
                return dict(payload, ok=False, status='incomplete',
                            error=result.get('glossary_read_error') or result.get('reason') or 'Incomplete queue')
        if export_to and accepted:
            payload["export"] = _merge_into_authoritative(_abs_path(export_to), accepted)
        elif export_to:
            payload["export"] = {
                "added": 0,
                "added_count": 0,
                "added_terms": [],
                "note": "no terms passed the recurrence gate",
            }

        runtime.shutdown()
        return payload
    except BaseException:
        runtime.shutdown()
        raise


def _store_review_result(args, project_folder, chapter_rel, res, results):
    """Пишет результат ревью главы: apply → поверх translated, иначе *_reviewed."""
    if res.get("ok") and res.get("html"):
        src_file = res.get("source_file")
        if src_file and args.apply:
            backup_dir = os.path.join(project_folder, "prereview_backups")
            os.makedirs(backup_dir, exist_ok=True)
            backup = os.path.join(backup_dir, os.path.basename(src_file) + ".orig")
            if not os.path.exists(backup):
                Path(backup).write_text(Path(src_file).read_text(encoding="utf-8"), encoding="utf-8")
            Path(src_file).write_text(res["html"], encoding="utf-8")
            res["applied"] = True
            res["backup"] = backup
            res["output"] = src_file
        elif src_file:
            stem, ext = os.path.splitext(src_file)
            out_file = f"{stem}_reviewed{ext or '.html'}"
            Path(out_file).write_text(res["html"], encoding="utf-8")
            res["applied"] = False
            res["output"] = out_file
    res.pop("html", None)
    results.append(res)


def command_review(args) -> dict:
    """Verify finished translations of a package against the CN source.

    Reads the translated HTML that `translate` wrote into the project folder,
    checks each chapter against the original with a dedicated review prompt, and
    writes a corrected copy next to it. Nothing is inserted into any EPUB here --
    that stays a separate, explicit step.
    """
    from . import review as review_mod

    runtime = HeadlessRuntime()
    app = runtime.bootstrap(include_engine=False)
    try:
        project_folder = _abs_path(args.project)
        epub_path = _abs_path(args.epub)
        pm = _project_manager(project_folder)

        chapters = select_chapters(
            epub_path,
            pm,
            mode=args.chapters,
            patterns=args.chapter or [],
            offset=args.offset,
            limit=args.limit,
        )
        if not chapters:
            raise CliError("No chapters selected for review.")

        prompt_template = _load_text_file(args.prompt_file)
        if not prompt_template:
            raise CliError("--prompt-file is required for review.")
        for token in ("{source}", "{text}"):
            if token not in prompt_template:
                raise CliError(f"Review prompt is missing the {token} placeholder.")

        # Optional per-novel rules injected into the universal prompt's {rules}
        # block. Keeps the prompt itself language- and book-agnostic.
        project_rules = _load_text_file(args.rules_file) or ""

        glossary = load_project_glossary(project_folder, args.glossary)

        api_config = _ensure_api_config_initialized()
        saved_settings = app.settings_manager.load_settings() or {}
        provider_id = _resolve_provider(api_config, saved_settings, args.provider)
        model_name, model_config = _resolve_model(
            api_config, provider_id, saved_settings, args.model
        )
        provider_conf = api_config.api_providers().get(provider_id) or {}
        endpoint = review_mod.resolve_endpoint(provider_id, provider_conf, model_config)
        anthropic_transport = review_mod.is_anthropic_provider(
            provider_id, provider_conf, endpoint
        )
        keys = _resolve_api_keys(
            api_config, app.settings_manager, provider_id, saved_settings, args
        )
        headers = review_mod.build_headers(
            provider_id, keys[0] if keys else None, anthropic=anthropic_transport
        )
        model_id = model_config.get("id") or model_name

        suffix = _resolve_build_suffix(args) or provider_conf.get("file_suffix")

        # chapter-package: ровно N глав в один запрос. У пакетного review в движке
        # есть свой предел — сумма (оригинал + перевод) ≤ max_chars=45000 (review.py);
        # при выросших главах фикс N даёт package_too_large на всех провайдерах
        # (929–930: 45682 на двух главах). Поэтому bookpipe режет пару по объёму
        # заранее и зовёт стадию дважды по одной главе; обходного порога здесь нет.
        pkg = max(1, int(getattr(args, "chapter_package", 0) or 0))
        if pkg > 1 and args.chapters == "translated":
            # "translated" отбирает главы по любой версии — пакет собираем только
            # из СОСЕДНИХ номеров, иначе в один запрос попадут дыры из прошлых глав.
            numbered = []
            for c in chapters:
                m = re.search(r"(\d+)", os.path.basename(c))
                if m:
                    numbered.append((int(m.group(1)), c))
            if numbered:
                start = numbered[0]
                chapters = [c for num, c in numbered if start[0] <= num < start[0] + pkg * len(numbered)]
        groups = [chapters[i:i + pkg] for i in range(0, len(chapters), pkg)] if pkg > 1 else [[c] for c in chapters]

        # Сверка числа абзацев cn↔перевод имеет смысл только для латинских оригиналов
        # (en/…): там абзац = абзац. Для zh/ja оригинал дробит мысль иначе, число
        # совпадает случайно; для таких книг сверка выключена, сеткой занимается
        # стадия repair (bookpipe). --para-check on/off переопределяет в обе стороны.
        para_check = getattr(args, "para_check", None) or (
            "off" if (getattr(args, "source_lang", None) or "").startswith(("zh", "ja"))
            else "on")

        results = []
        for group in groups:
            if len(group) > 1:
                res_bundle = review_mod.review_package(
                    cn_epub=epub_path,
                    chapters=group,
                    project_folder=project_folder,
                    pm=pm,
                    suffix=suffix,
                    glossary=glossary,
                    prompt_template=prompt_template,
                    endpoint=endpoint,
                    headers=headers,
                    model_id=model_id,
                    project_rules=project_rules,
                    timeout=args.timeout or review_mod.DEFAULT_TIMEOUT,
                    anthropic=anthropic_transport,
                    para_check=para_check,
                )
                for (chapter_rel, res) in res_bundle:
                    _store_review_result(args, project_folder, chapter_rel, res, results)
                continue

            chapter_rel = group[0]
            # Same lookup build_epub uses, so review reads exactly the file that
            # assembly would pick up.
            versions = pm.get_versions_for_original(chapter_rel)
            rel_path = _choose_translation_rel_path(versions, suffix)
            if not rel_path:
                rel_path = _choose_translation_rel_path(versions)
            if not rel_path:
                results.append({"chapter": chapter_rel, "ok": False,
                                "status": "no_translation"})
                continue

            src_file = os.path.join(project_folder, rel_path)
            if not os.path.exists(src_file):
                results.append({"chapter": chapter_rel, "ok": False,
                                "status": "missing_file", "path": src_file})
                continue

            translated_html = Path(src_file).read_text(encoding="utf-8")
            res = review_mod.review_chapter(
                cn_epub=epub_path,
                chapter_rel=chapter_rel,
                translated_html=translated_html,
                glossary=glossary,
                prompt_template=prompt_template,
                endpoint=endpoint,
                headers=headers,
                model_id=model_id,
                project_rules=project_rules,
                timeout=args.timeout or review_mod.DEFAULT_TIMEOUT,
                anthropic=anthropic_transport,
                para_check=para_check,
            )

            if res.get("ok") and res.get("html"):
                if args.apply:
                    # Overwrite the translation in place. This is what makes the
                    # reviewed text reach the EPUB: add_new_chapters.py discovers
                    # files by chap_<n>_translated_<suffix>.html, and \w+ also
                    # matches "gl_reviewed", so leaving a second candidate in the
                    # insertion folder would let os.listdir() order decide which
                    # version lands in the book.
                    #
                    # The backup must live OUTSIDE that folder for the same
                    # reason: that script uses re.match, which is not anchored at
                    # the end, so "chap_924_translated_gl.html.prereview" still
                    # matches the pattern and would itself become a rival
                    # candidate. A sibling directory keeps discovery unambiguous.
                    backup_dir = os.path.join(project_folder, "prereview_backups")
                    os.makedirs(backup_dir, exist_ok=True)
                    backup = os.path.join(
                        backup_dir, os.path.basename(src_file) + ".orig")
                    if not os.path.exists(backup):
                        Path(backup).write_text(translated_html, encoding="utf-8")
                    Path(src_file).write_text(res["html"], encoding="utf-8")
                    res["applied"] = True
                    res["backup"] = backup
                    res["output"] = src_file
                else:
                    stem, ext = os.path.splitext(src_file)
                    out_file = f"{stem}_reviewed{ext or '.html'}"
                    Path(out_file).write_text(res["html"], encoding="utf-8")
                    res["applied"] = False
                    res["output"] = out_file
                res["source_file"] = src_file
            res.pop("html", None)
            results.append(res)

        ok_count = sum(1 for r in results if r.get("ok"))
        changed = sum(1 for r in results if r.get("status") == "changed")
        return {
            "ok": ok_count == len(results),
            "epub": epub_path,
            "project": project_folder,
            "provider": provider_id,
            "model": model_name,
            "applied": bool(args.apply),
            "reviewed": ok_count,
            "changed": changed,
            "total_edits": sum(r.get("edit_count", 0) for r in results),
            "total": len(results),
            "results": results,
        }
    finally:
        runtime.shutdown()


def _add_common_project_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epub", required=True, help="Source EPUB path.")
    parser.add_argument("--project", required=True, help="Translator project/output folder.")
    parser.add_argument("--chapters", choices=["pending", "all", "translated"], default="pending")
    parser.add_argument("--chapter", action="append", help="Chapter glob/substr filter. Can be repeated.")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", help="Provider id, e.g. gemini, deepseek, openrouter, local.")
    parser.add_argument("--model", help="Model display name from config/api_providers.json.")
    parser.add_argument("--api-key", action="append", help="API key/session token. Can be repeated.")
    parser.add_argument("--api-key-file", help="Text file with one API key per line.")
    parser.add_argument("--all-keys", action="store_true", help="Use all configured keys for the provider.")
    parser.add_argument("--workers", type=int, help="Number of parallel workers.")
    parser.add_argument("--rpm", type=int, help="Per-worker/request pool RPM limit override.")
    parser.add_argument("--temperature", type=float, help="Temperature override.")
    parser.add_argument("--mode", choices=["saved", "single", "batch", "chunk", "sequential"], default="saved")
    parser.add_argument("--task-size", type=int, help="Input char limit for batch/chunk task building.")
    parser.add_argument("--splits", type=int, default=1, help="Sequential mode chain count.")
    parser.add_argument("--force-accept", action="store_true", help="Skip HTML validation rejection.")
    parser.add_argument("--json-epub", action="store_true", help="Use JSON EPUB transport pipeline.")
    parser.add_argument("--prompt-file", help="Custom translation prompt file.")
    parser.add_argument("--glossary", help="Glossary JSON path. Defaults to <project>/project_glossary.json.")
    parser.add_argument("--settings-json", help="JSON file with final settings overrides.")


def _cleanup_chapter_artifacts(project_folder: str, ch_stem: str) -> None:
    """Remove only the current chapter's translated files and translation_map entry.

    Keeps other chapters, glossaries, and backup directories untouched.
    """
    if not project_folder or not os.path.isdir(project_folder):
        return
    root_abs = os.path.abspath(project_folder)
    map_path = os.path.join(project_folder, "translation_map.json")
    if os.path.isfile(map_path):
        try:
            with open(map_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            removed_any = False
            for key in list(data.keys()):
                key_stem = os.path.splitext(os.path.basename(str(key).replace("\\", "/")))[0]
                if key_stem != ch_stem:
                    continue
                versions = data.pop(key)
                removed_any = True
                if isinstance(versions, dict):
                    for rel_path in versions.values():
                        if not isinstance(rel_path, str) or not rel_path.strip():
                            continue
                        target = os.path.abspath(os.path.join(root_abs, rel_path))
                        try:
                            if os.path.commonpath([root_abs, target]) == root_abs and os.path.isfile(target):
                                os.remove(target)
                        except OSError:
                            pass
            if removed_any:
                try:
                    with open(map_path, "w", encoding="utf-8") as fh:
                        json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
                except OSError:
                    pass

    prefix = f"{ch_stem}_translated_"
    for dirpath, dirnames, filenames in os.walk(project_folder):
        dirnames[:] = [d for d in dirnames if not d.endswith("_backups")]
        for fname in filenames:
            if fname.startswith(prefix):
                try:
                    os.remove(os.path.join(dirpath, fname))
                except OSError:
                    pass


def command_pipeline(args) -> dict:
    """Run automated end-to-end chapter pipeline (translate -> review -> polish -> verify -> insert/publish)."""
    import glob
    import subprocess

    epub_path = _abs_path(args.epub)
    project_folder = _abs_path(args.project)

    raw_chapter = None
    if getattr(args, "chapter", None):
        raw_chapter = args.chapter[0] if isinstance(args.chapter, list) else str(args.chapter)
    if not raw_chapter:
        raise CliError("Chapter must be specified via --chapter (e.g. 196 or chapter_00196.xhtml).")

    m = re.search(r"(\d+)", os.path.basename(raw_chapter))
    if not m:
        raise CliError(f"Cannot extract chapter number from '{raw_chapter}'.")
    ch_num = int(m.group(1))
    ch_file = f"chapter_{ch_num:05d}.xhtml"
    ch_stem = f"chapter_{ch_num:05d}"

    stages_dir = f"/tmp/hr{ch_num}-stages"
    os.makedirs(stages_dir, exist_ok=True)

    cli_script = os.path.abspath(sys.argv[0])

    provider = getattr(args, "provider", None) or "agy"
    model = getattr(args, "model", None) or ("Gemini 3.8 Flash (High)" if provider == "agy" else "DeepSeek V4 Flash (AR)")
    retry_model = getattr(args, "retry_model", None) or ("Gemini 3.8 Flash (Medium)" if provider == "agy" and "High" in str(model) else None)
    fallback_p = getattr(args, "fallback_provider", None) or "agentrouter"
    fallback_m = getattr(args, "fallback_model", None) or "DeepSeek V4 Flash (AR)"
    # Цепочка резерва для TRANSLATE: (provider, model) в порядке попыток.
    # По умолчанию — ровно одна ступень (fallback_p/fallback_m), как раньше;
    # --fallback-chain "boss:DeepSeek V4.1 Flash (Boss),dphn:DeepSeek V4.1 Flash (DPHN)"
    # задаёт несколько ступеней, которые перебираются по порядку.
    # Ступень вида "model:Ключ из api_providers.json" (без провайдера впереди)
    # — это модель-режим чужого провайдера: провайдер, ключ и base_url ищутся
    # по имени модели, поэтому секции dphn в конфиге больше не нужно.
    import json as _json
    _cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "config", "api_providers.json")
    _providers_cfg = _json.load(open(_cfg_path, encoding="utf-8")) \
        if os.path.isfile(_cfg_path) else {}

    def _resolve_model_provider(model_name):
        for pname, pcfg in _providers_cfg.items():
            if model_name in ((pcfg or {}).get("models") or {}):
                return pname
        return None

    fb_chain = []
    for item in (getattr(args, "fallback_chain", None) or "").split(","):
        item = item.strip()
        if not item:
            continue
        p, sep, m = item.partition(":")
        if not sep:
            p, m = "", p
        p, m = p.strip(), m.strip()
        if not p:
            p = _resolve_model_provider(m)
            if not p:
                raise CliError(f"unknown provider for model '{m}' in --fallback-chain")
        fb_chain.append((p, m or fallback_m))
    if not fb_chain:
        fb_chain = [(fallback_p, fallback_m)]
    rev_provider = getattr(args, "review_provider", None) or provider
    rev_model = getattr(args, "review_model", None) or ("Gemini 3.8 Flash (High)" if rev_provider == "agy" else (model if rev_provider == provider else "DeepSeek V4 Flash (AR)"))
    glossary = getattr(args, "glossary", None) or "/home/almaz/projects/hundred-reigns/glossary/glossary.json"
    prompt_file = getattr(args, "prompt_file", None) or "config/hundred_reigns_prompt.txt"
    rev_prompt_file = getattr(args, "review_prompt_file", None) or "config/hundred_reigns_review_prompt.txt"
    pol_prompt_file = getattr(args, "polish_prompt_file", None) or "config/hundred_reigns_polish_prompt.txt"
    realign_prompt_file = getattr(args, "realign_prompt_file", None) or "config/hundred_reigns_realign_prompt.txt"
    timeout_sec = getattr(args, "timeout", None) or 600
    retries = getattr(args, "retries", None) or 2
    primary_chain = [(provider, model)]
    if retry_model and retry_model != model:
        primary_chain.append((provider, retry_model))

    print("=" * 50)
    print(f"СТАРТ КОНВЕЙЕРА: Глава {ch_num} ({provider} / {model})")
    print(f"Время: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

    # 1. TRANSLATE
    print(f"=== [1/3] TRANSLATE ({datetime.datetime.now().strftime('%H:%M:%S')}) ===")
    src_html = None
    candidate_patterns = [
        os.path.join(project_folder, "EPUB", f"{ch_stem}_translated_*.html"),
        os.path.join(f"/tmp/hr{ch_num}", "EPUB", f"{ch_stem}_translated_*.html"),
        os.path.join(f"/tmp/hr{ch_num}_agy", "EPUB", f"{ch_stem}_translated_*.html"),
        os.path.join(f"/tmp/hr{ch_num}_ar", "EPUB", f"{ch_stem}_translated_*.html"),
    ]
    for pat in candidate_patterns:
        for f in glob.glob(pat):
            if os.path.isfile(f) and os.path.getsize(f) > 0:
                src_html = f
                print(f"  Найден существующий перевод: {src_html}")
                break
        if src_html:
            break

    def run_sub_cmd(cmd_list, log_path=None):
        print(f"  [RUN] {' '.join(cmd_list[:6])}...")
        log_fh = open(log_path, "w", encoding="utf-8") if log_path else None
        try:
            proc = subprocess.Popen(
                cmd_list,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            out_lines = []
            for line in proc.stdout:
                if log_fh:
                    log_fh.write(line)
                    log_fh.flush()
                out_lines.append(line)
                if any(k in line for k in ("TASK", "STRATEGY", "AGY", "ERROR", "ОШИБКА", "FAIL", "completed", "Карточка", "Зарегистрирована")):
                    print(f"  {line.strip()}")
            proc.wait()
            return proc.returncode, "".join(out_lines)
        finally:
            if log_fh:
                log_fh.close()

    if not src_html:
        os.makedirs(project_folder, exist_ok=True)
        primary_ok = False
        trans_log = f"/tmp/hr{ch_num}-translate.log"

        def _mk_cmds(prov, mdl):
            plan_cmd = [
                sys.executable, cli_script, "--compact", "plan",
                "--epub", epub_path, "--project", project_folder,
                "--chapter", ch_file, "--provider", prov,
                "--model", mdl, "--api-key", "DUMMY",
                "--glossary", glossary, "--prompt-file", prompt_file,
                "--mode", "batch", "--task-size", "13000"
            ]
            trans_cmd = [
                sys.executable, cli_script, "--compact", "translate",
                "--epub", epub_path, "--project", project_folder,
                "--chapter", ch_file, "--provider", prov,
                "--model", mdl, "--api-key", "DUMMY",
                "--glossary", glossary, "--prompt-file", prompt_file,
                "--mode", "batch", "--task-size", "13000",
                "--timeout", str(timeout_sec), "--verbose"
            ]
            return plan_cmd, trans_cmd

        def _has_output():
            return any(
                os.path.isfile(g) and os.path.getsize(g) > 0
                for g in glob.glob(os.path.join(project_folder, "EPUB", f"{ch_stem}_translated_*.html"))
            )

        # Единая цепочка попыток: primary -> retry_model (обычно agy Medium)
        # -> ступени фолбэка (boss DeepSeek -> dphn ...). Порядок задан
        # primary_chain + fb_chain и НЕ перемешивается.
        attempt_chain = []
        for p_, m_ in primary_chain:
            attempt_chain.append((p_, m_, False))
        for p_, m_ in fb_chain:
            attempt_chain.append((p_, m_, True))

        translated_by = None
        chain_errors = []
        for idx, (prov, mdl, is_fb) in enumerate(attempt_chain):
            tag = "попытка"
            if is_fb:
                print(f"  [FALLBACK] ступень {idx + 1}/{len(attempt_chain)}: {prov} / {mdl}...")
            else:
                print(f"  [translate] {tag}: {prov} / {mdl}...")
            if not is_fb:
                _plan_cmd, _trans_cmd = _mk_cmds(prov, mdl)
                print("  Планирование (plan)...")
                rc_plan, out_plan = run_sub_cmd(_plan_cmd, f"/tmp/hr{ch_num}-plan.log")
                if rc_plan != 0:
                    print(f"  [ОШИБКА] Этап PLAN упал: {out_plan[-300:]}")
                    chain_errors.append(f"{prov}/{mdl}: PLAN rc={rc_plan}")
                    continue
            else:
                _cleanup_chapter_artifacts(project_folder, ch_stem)
                os.makedirs(project_folder, exist_ok=True)
                _plan_cmd, _trans_cmd = _mk_cmds(prov, mdl)
                run_sub_cmd(_plan_cmd, f"/tmp/hr{ch_num}-plan-fb.log")
            trans_log = f"/tmp/hr{ch_num}-translate-{prov}.log"
            rc, out = run_sub_cmd(_trans_cmd, trans_log)
            ok_out = _has_output()
            is_safety = any(k in out.lower() for k in (
                "contentfiltererror", "safety", "content policy", "filter", "blocked", "0 tokens", "пустой ответ",
                "фильтр", "блокировк", "политик", "безопасност", "заблокирован"
            ))
            if rc == 0 and ok_out and not is_safety:
                translated_by = f"{prov} / {mdl}"
                break
            print(f"  [translate] сбой ступени {prov} / {mdl} (safety={is_safety}, rc={rc}, output={ok_out})")
            chain_errors.append(f"{prov}/{mdl}: rc={rc} safety={is_safety} out={ok_out}")
            if is_fb:
                continue
        if not translated_by:
            raise CliError("Ни одна ступень перевода не сработала: " + "; ".join(chain_errors))
        print(f"  [translate] перевод готов ({translated_by})")

        for f in glob.glob(os.path.join(project_folder, "EPUB", f"{ch_stem}_translated_*.html")):
            if os.path.isfile(f) and os.path.getsize(f) > 0:
                src_html = f
                break
        if not src_html:
            raise CliError(f"Translation completed but output file not found in {project_folder}/EPUB/.")
        print(f"  OK: Перевод завершён -> {src_html}")

    # Сбор и добавление новых терминов (harvest-terms)
    if glossary and os.path.isfile(glossary):
        print(f"\n=== СБОР НОВЫХ ТЕРМИНОВ ({datetime.datetime.now().strftime('%H:%M:%S')}) ===")
        harvest_cmd = [
            sys.executable, cli_script, "--compact", "harvest-terms",
            "--project", project_folder,
            "--epub", epub_path,
            "--export-to", glossary,
        ]
        rc, h_out = run_sub_cmd(harvest_cmd, f"/tmp/hr{ch_num}-harvest.log")
        if rc == 0:
            try:
                m_json = re.search(r'(\{[\s\S]*"ok":\s*true[\s\S]*\})', h_out)
                if m_json:
                    h_data = json.loads(m_json.group(1))
                    terms = h_data.get("terms", [])
                    export = h_data.get("export") or {}
                    raw_added = export.get("added")
                    added_count = export.get("added_count")
                    if added_count is None:
                        added_count = len(raw_added) if isinstance(raw_added, list) else int(raw_added or 0)
                    added_terms = export.get("added_terms")
                    if added_terms is None:
                        added_terms = raw_added if isinstance(raw_added, list) else []
                    added_originals = {a.get("original") for a in added_terms if isinstance(a, dict)}
                    for c in h_data.get("conflicts") or []:
                        print(f"  [HARVEST] КОНФЛИКТ {c['original']}: оставлено '{c['kept']['rus']}' "
                              f"({c['kept']['role']}), отброшено '{c['dropped']['rus']}' ({c['dropped']['role']}) — сверить вручную")
                    print(f"  [HARVEST] Предложено терминов: {len(terms)}, добавлено в глоссарий: {added_count}")
                    for t in terms:
                        status = "ДОБАВЛЕН" if t.get("original") in added_originals else "уже был"
                        print(f"    * {t.get('original')} -> {t.get('rus')} ({t.get('note')}) [{status}]")
            except Exception as e:
                print(f"  [HARVEST] Ошибка вывода отчёта: {e}")
        else:
            print(f"  [HARVEST] Предупреждение: harvest-terms завершился с кодом {rc}")

    # 2. REVIEW & POLISH
    print(f"=== [2/3] REVIEW & POLISH ({datetime.datetime.now().strftime('%H:%M:%S')}) ===")
    rev_prj = os.path.join(stages_dir, "review")
    rev_epub_dir = os.path.join(rev_prj, "EPUB")
    os.makedirs(rev_epub_dir, exist_ok=True)
    rev_in = os.path.join(rev_epub_dir, f"{ch_stem}_translated_ar.html")
    rev_out = os.path.join(rev_epub_dir, f"{ch_stem}_translated_ar_reviewed.html")
    shutil.copy2(src_html, rev_in)

    with open(os.path.join(rev_prj, "translation_map.json"), "w", encoding="utf-8") as fh:
        json.dump({f"EPUB/{ch_file}": {"_translated_ar.html": f"EPUB/{ch_stem}_translated_ar.html"}}, fh, indent=2)

    def execute_stage(name, prj_dir, prompt_p, log_p, apply_flag=False):
        stage_provider = rev_provider
        stage_model = rev_model
        max_stage_attempts = 4 if fallback_p else 3
        for attempt in range(1, max_stage_attempts + 1):
            print(f"  [{name}] попытка {attempt}/{max_stage_attempts} ({stage_provider} / {stage_model})...")
            # Пер-попыточный лог: run_sub_cmd открывает файл в режиме "w", поэтому
            # общий log_p затирал вывод предыдущих попыток и разбор провала был
            # невозможен (результат попытки 1 терялся после старта попытки 2).
            attempt_log_p = log_p
            if log_p:
                root, ext = os.path.splitext(log_p)
                attempt_log_p = f"{root}-{name}-a{attempt}{ext or '.log'}"
            cmd = [
                sys.executable, cli_script, "--compact", "review",
                "--epub", epub_path, "--project", prj_dir,
                "--chapters", "translated", "--provider", stage_provider,
                "--model", stage_model, "--api-key", "DUMMY",
                "--glossary", glossary, "--prompt-file", prompt_p,
                "--timeout", str(timeout_sec)
            ]
            if apply_flag:
                cmd.append("--apply")
            rc, out = run_sub_cmd(cmd, attempt_log_p)
            expected_out = os.path.join(prj_dir, "EPUB", f"{ch_stem}_translated_ar.html" if apply_flag else f"{ch_stem}_translated_ar_reviewed.html")
            if os.path.isfile(expected_out) and os.path.getsize(expected_out) > 0 and '"ok": true' in out:
                print(f"  [{name}] успешно -> {expected_out}")
                return expected_out
            # Раньше здесь стояло `if stage_provider != fallback_p:` и при
            # fallback_p == agy (как сейчас, чтобы обойти мёртвые agentrouter/boss)
            # блок не выполнялся вообще: High никогда не снижался до Medium и все
            # попытки молча жгли по 200 с на той же модели. Деградация теперь
            # считается всегда, а решение о смене провайдера принимается внутри.
            if True:
                is_safety = any(k in out.lower() for k in (
                    "contentfiltererror", "safety", "content policy", "filter", "blocked", "0 tokens", "пустой ответ"
                ))
                # Модель стартовала и не выдала ни символа до первого-токен-дедлайна
                # (review.py, AGY_FIRST_TOKEN_TIMEOUT). Это не «сбой сети»:
                # повторять ту же модель бессмысленно — снижаемся сразу.
                is_silent = ("silent_model" in out) or ("не выдал ни одного символа" in out)
                # Молчание снижает только agy/High -> Medium (ветка ниже), а не
                # уводит сразу на чужой провайдер.
                can_fallback = bool(fallback_p) and (fallback_p != stage_provider or fallback_m != stage_model)
                if is_safety or (attempt >= max_stage_attempts and can_fallback) or (
                        attempt >= 2 and can_fallback and not (stage_provider == "agy" and "High" in str(stage_model))):
                    reason = ("safety filter" if is_safety else
                              "модель молчит" if is_silent else "исчерпаны попытки Gemini")
                    print(f"  [{name}] сбой {stage_provider} ({reason}), переключаемся на fallback {fallback_p} ({fallback_m})...")
                    stage_provider = fallback_p
                    stage_model = fallback_m
                else:
                    if stage_provider == "agy" and "High" in str(stage_model):
                        # Молчание — повод снизиться сразу; сетевой сбой — тоже,
                        # раньше это ветка и так давала Medium.
                        stage_model = "Gemini 3.8 Flash (Medium)"
                        tag = "молчит" if is_silent else "сбой"
                        print(f"  [{name}] {tag} {stage_provider}/High, "
                              f"снижаем до {stage_model}...")
                    else:
                        print(f"  [{name}] сетевой сбой {stage_provider}, повторная попытка...")
            time.sleep(3)
        raise CliError(f"Стадия {name} не удалась после {max_stage_attempts} попыток.")

    if os.path.isfile(rev_out) and os.path.getsize(rev_out) > 0:
        print(f"  пропуск: {rev_out} уже существует")
    else:
        execute_stage("review", rev_prj, rev_prompt_file, f"/tmp/hr{ch_num}-review.log")

    pol_prj = os.path.join(stages_dir, "polish")
    pol_epub_dir = os.path.join(pol_prj, "EPUB")
    os.makedirs(pol_epub_dir, exist_ok=True)
    pol_in = os.path.join(pol_epub_dir, f"{ch_stem}_translated_ar.html")
    pol_out = pol_in

    if os.path.isfile(pol_out) and os.path.getsize(pol_out) > 0 and os.path.exists(os.path.join(pol_prj, "prereview_backups")):
        print(f"  пропуск: {pol_out} уже отполирован")
    else:
        with open(os.path.join(pol_prj, "translation_map.json"), "w", encoding="utf-8") as fh:
            json.dump({f"EPUB/{ch_file}": {"_translated_ar.html": f"EPUB/{ch_stem}_translated_ar.html"}}, fh, indent=2)
        shutil.copy2(rev_out, pol_in)
        execute_stage("polish", pol_prj, pol_prompt_file, f"/tmp/hr{ch_num}-polish.log", apply_flag=True)

    # 3. VERIFY PARAGRAPHS
    print(f"=== [3/3] СВЕРКА АБЗАЦЕВ ({datetime.datetime.now().strftime('%H:%M:%S')}) ===")
    with zipfile.ZipFile(epub_path) as z:
        src_raw = z.read(f"EPUB/{ch_file}").decode("utf-8")
    src_p = len([p.strip() for p in re.findall(r"<p[ >](.*?)</p>", src_raw, flags=re.S) if p.strip()])

    raw = Path(pol_out).read_text(encoding="utf-8")
    idx = raw.find("<body")
    body = raw[idx:] if idx != -1 else raw
    body = re.sub(r"\s*<!--\s*NEW_TERMS.*?-->\s*$", "", body, flags=re.S)
    paras = re.findall(r"<p>(.*?)</p>", body, flags=re.S)
    paras = [p.strip() for p in paras if p.strip()]
    if paras and re.match(r"^Глава\s+\d+:", paras[0]):
        paras = paras[1:]
    ru_p = len(paras)
    matched = (src_p == ru_p)
    diff = ru_p - src_p

    print("=" * 50)
    print(f"ИТОГОВАЯ СВЕРКА АБЗАЦЕВ (Глава {ch_num}):")
    print(f"  Оригинал (EN): {src_p}")
    print(f"  Полиш    (RU): {ru_p}")
    if matched:
        print(f"  Результат:    СОВПАДАЮТ ({ru_p}/{src_p}) [OK]")
    else:
        print(f"  Результат:    НЕ СОВПАДАЮТ (разница: {diff:+d}) [ВНИМАНИЕ]")
        print(f"  [REALIGN] Запуск этапа ИИ для выравнивания структуры (разница: {diff:+d})...")
        realign_prj = os.path.join(stages_dir, "realign")
        realign_epub_dir = os.path.join(realign_prj, "EPUB")
        os.makedirs(realign_epub_dir, exist_ok=True)
        realign_in = os.path.join(realign_epub_dir, f"{ch_stem}_translated_ar.html")
        realign_out = os.path.join(realign_epub_dir, f"{ch_stem}_translated_ar.html")
        shutil.copy2(pol_out, realign_in)
        with open(os.path.join(realign_prj, "translation_map.json"), "w", encoding="utf-8") as fh:
            json.dump({f"EPUB/{ch_file}": {"_translated_ar.html": f"EPUB/{ch_stem}_translated_ar.html"}}, fh, indent=2)
        try:
            execute_stage("realign", realign_prj, realign_prompt_file, f"/tmp/hr{ch_num}-realign.log", apply_flag=True)
            if os.path.isfile(realign_out) and os.path.getsize(realign_out) > 0:
                raw_realign = Path(realign_out).read_text(encoding="utf-8")
                idx_r = raw_realign.find("<body")
                body_r = raw_realign[idx_r:] if idx_r != -1 else raw_realign
                new_ru_p = len(re.findall(r"<p[ >]", body_r))
                print(f"  [REALIGN] Результат выравнивания: {new_ru_p} <p> (цель: {src_p})")
                if new_ru_p == src_p:
                    print("  [REALIGN] Успешно! Структура выровнена 1:1.")
                    shutil.copy2(realign_out, pol_out)
                    ru_p = new_ru_p
                    diff = 0
                    matched = True
                else:
                    print(f"  [REALIGN] Модель не свела разницу (осталось {abs(new_ru_p - src_p)}).")
        except Exception as e:
            print(f"  [REALIGN] Ошибка этапа выравнивания: {e}")
    print("=" * 50)
    print(f"Готовый файл: {pol_out}")

    insert_res = None
    if getattr(args, "insert_epub", False):
        print(f"Вшивание главы {ch_num} в RU EPUB...")
        ins_cmd = [
            sys.executable, "/home/almaz/projects/hundred-reigns/insert_chapter.py",
            "--number", str(ch_num),
            "--input", pol_out,
            "--source-epub", epub_path
        ]
        rc, out = run_sub_cmd(ins_cmd)
        insert_res = {"ok": rc == 0, "output": out}

    publish_res = None
    if getattr(args, "publish", False):
        print(f"Публикация в WebDAV...")
        pub_cmd = ["sudo", sys.executable, "/home/almaz/projects/hundred-reigns/publish_epub.py"]
        rc, out = run_sub_cmd(pub_cmd)
        publish_res = {"ok": rc == 0, "output": out}

    return {
        "ok": matched,
        "chapter": ch_num,
        "chapter_file": ch_file,
        "polished_file": pol_out,
        "paragraphs_match": matched,
        "src_paragraphs": src_p,
        "ru_paragraphs": ru_p,
        "diff": diff,
        "insert_result": insert_res,
        "publish_result": publish_res
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="translator-cli",
        description="Headless CLI tools for the EPUB translator.",
    )
    parser.add_argument("--compact", action="store_true", help="Print compact JSON.")
    parser.add_argument("--debug", action="store_true", help="Include traceback in JSON errors.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser("status", help="Show providers, keys, saved settings, and optional project status.")
    status.add_argument("--project")
    status.add_argument("--epub")
    status.set_defaults(func=command_status)

    plan = subparsers.add_parser("plan", help="Build a translation task plan without calling APIs.")
    _add_common_project_args(plan)
    _add_common_run_args(plan)
    plan.set_defaults(func=command_plan)

    translate = subparsers.add_parser("translate", help="Run a full headless translation session.")
    _add_common_project_args(translate)
    _add_common_run_args(translate)
    translate.add_argument("--timeout", type=int, help="Stop the session after N seconds.")
    translate.add_argument("--verbose", action="store_true", help="Mirror app log messages to stderr.")
    translate.set_defaults(func=command_translate)

    review = subparsers.add_parser("review", help="Verify finished translations against the CN source and write corrected copies.")
    _add_common_project_args(review)
    _add_common_run_args(review)
    review.add_argument("--suffix", help="Explicit translation_map suffix to review.")
    review.add_argument("--rules-file", help="Optional per-novel rules file injected into the prompt's {rules} block. Keeps the review prompt itself book-agnostic.")
    review.add_argument("--timeout", type=int, help="Per-chapter API timeout in seconds.")
    review.add_argument("--source-lang", default=None, dest="source_lang",
                        help="Язык оригинала книги (zh/en/ja/…). От него зависит сверка абзацев: "
                             "для zh/ja она по умолчанию выключена (абзац не совпадает с абзацем перевода).")
    review.add_argument("--para-check", choices=("on", "off"), default=None, dest="para_check",
                        help="Сверка числа абзацев cn↔перевод в ответе модели. "
                             "По умолчанию off для zh/ja, on для остальных.")
    review.add_argument("--chapter-package", type=int, default=0, dest="chapter_package",
                        help="Review N consecutive chapters in ONE model call (split back by markers). 0/1 = one chapter per call.")
    review.add_argument("--apply", action="store_true", help="Overwrite the translated file in place (keeps a .prereview backup) so the reviewed text is what gets inserted. Without this, writes a separate _reviewed.html for inspection.")
    review.set_defaults(func=command_review)

    realign = subparsers.add_parser(
        "realign", help="Bring the translation's <p> grid back to the source chapter (model stage).")
    _add_common_project_args(realign)
    _add_common_run_args(realign)
    realign.add_argument("--suffix", help="translation_map/file suffix to realign (default: provider suffix).")
    realign.add_argument("--timeout", type=int, help="Per-chapter API timeout in seconds.")
    realign.add_argument("--apply", action="store_true",
                         help="Overwrite the source file in place (keeps a prerealign_backups copy).")
    realign.add_argument("--verbose", action="store_true",
                         help="Print the exact prompt and the model reply (stderr) for debugging.")
    realign.set_defaults(func=command_realign)

    regrid = subparsers.add_parser(
        "regrid", help="Restore the <p> grid of stage files to their input's grid (no model call).")
    regrid.add_argument("--project", required=True,
                        help="Stage project folder, e.g. <book>/stages/g303-303/review.")
    regrid.add_argument("--input-dir",
                        help="Where the stage input lives (default: <project>/prereview_backups).")
    regrid.add_argument("--suffix", help="Filter stage files by name substring (e.g. _tokenharbor).")
    regrid.add_argument("--chapter", action="append", help="Chapter glob/substr filter. Can be repeated.")
    regrid.add_argument("--apply", action="store_true",
                        help="Write the repaired grid over the stage file (keeps a regrid_backups copy).")
    regrid.set_defaults(func=command_regrid)

    glossary = subparsers.add_parser("glossary", help="Extract new glossary terms from chapters using the program's glossary engine, and optionally supplement the authoritative glossary file.")
    _add_common_project_args(glossary)
    _add_common_run_args(glossary)
    glossary.add_argument('--translation-epub', help='Extract literal terms from a parallel Russian EPUB. Select by source --chapter, ignoring project history.')
    glossary.add_argument('--translation-task-file', help='Override the paired glossary task instructions.')
    glossary.add_argument('--dry-run', action='store_true', help='Plan paired tasks without model calls or writes.')
    glossary.add_argument("--glossary-prompt-file", help="Glossary generation prompt (defaults to config/default_glossary_prompt.txt). This is NOT the translation prompt.")
    glossary.add_argument("--admission-file", help="Extra gatekeeping block appended to the generation prompt so terms are added only as a last resort (e.g. config/glossary_admission_threshold.txt).")
    glossary.add_argument("--no-admission-file", action="store_true", help="Do not append the default paired-generation admission threshold.")
    glossary.add_argument("--merge-mode", choices=["supplement", "update", "accumulate"], default="supplement", help="supplement (default): existing entries always win, only genuinely new terms are kept.")
    glossary.add_argument("--new-terms-limit", type=int, default=0, help="Hard cap on new terms per task; 0 disables the cap.")
    glossary.add_argument("--export-to", help="Authoritative glossary JSON to supplement with the new terms (a timestamped .bak is written first). Without this flag nothing outside the project folder is touched.")
    glossary.add_argument("--min-ahead", type=int, default=0, help="Recurrence gate: keep a new term only if it occurs at least N times in the chapters AFTER the processed ones. 0 disables the gate. The model only sees the current package, so recurrence is measured here, not guessed by the model.")
    glossary.add_argument("--ahead-limit", type=int, default=0, help="Scan at most N following chapters for the recurrence gate; 0 scans to the end of the book.")
    glossary.add_argument("--timeout", type=int, help="Session timeout in seconds.")
    glossary.add_argument("--verbose", action="store_true", help="Mirror app log messages to stderr.")
    glossary.set_defaults(func=command_glossary)

    def command_harvest_terms(args) -> dict:
        """Collect <!--NEW_TERMS [...]--> tails the translator appended after
        </html> during a translate run, strip them from the translated HTML
        files, and optionally supplement the authoritative glossary.

        The tail format is defined by the translation prompt (see the
        GLOSSARY FEEDBACK section), so this command needs no API access: it
        only reads what the model already wrote. Recurrence gating reuses the
        same --min-ahead mechanics as the glossary subcommand: a term that
        never reappears in the following chapters is rejected, because the
        model cannot know that from its fragment alone.
        """
        project_folder = _abs_path(args.project)
        epub_path = _abs_path(args.epub)
        if not os.path.isdir(project_folder):
            raise CliError(f"Project folder not found: {project_folder}")
        if not os.path.isfile(epub_path):
            raise CliError(f"EPUB file not found: {epub_path}")
        if not zipfile.is_zipfile(epub_path):
            raise CliError(f"Invalid EPUB file: {epub_path}")
        export_to = getattr(args, "export_to", None)
        export_path = _abs_path(export_to) if export_to else None
        if export_path:
            existing_export = _load_json_file(export_path, default=[])
            if not isinstance(existing_export, (list, dict)):
                raise CliError(f"Authoritative glossary must be a JSON list or object: {export_path}")

        # Хвостов в файле может быть несколько: переводчик пишет свой после
        # </html>, ревью дописывает второй. Ищем ВСЕ и срезаем все, иначе
        # первый остаётся в тексте и утекает в EPUB комментарием.
        tail_re = re.compile(
            r"<!--\s*NEW_TERMS\s*(\[.*?\])\s*-->", re.DOTALL
        )
        scan_root = project_folder
        harvested: dict[str, list] = {}
        cleaned_files: list[str] = []
        pending_cleanups: list[tuple[str, str, str]] = []
        parse_errors: list[dict] = []

        for dirpath, _dirnames, filenames in os.walk(scan_root):
            for fname in filenames:
                if not fname.endswith((".html", ".xhtml")):
                    continue
                if "_translated_" not in fname and "_reviewed" not in fname:
                    continue
                fpath = os.path.join(dirpath, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as fh:
                        content = fh.read()
                except OSError as exc:
                    parse_errors.append({"file": fname, "error": str(exc)})
                    continue
                matches = list(tail_re.finditer(content))
                if not matches:
                    continue
                rel = os.path.relpath(fpath, project_folder)
                chapter_terms = []
                bad = False
                for m in matches:
                    try:
                        terms = json.loads(m.group(1))
                        if not isinstance(terms, list):
                            raise ValueError("not a JSON array")
                    except (ValueError, json.JSONDecodeError) as exc:
                        parse_errors.append({"file": rel, "error": f"bad NEW_TERMS JSON: {exc}"})
                        bad = True
                        continue
                    for t in terms:
                        if isinstance(t, dict) and str(t.get("original") or "").strip():
                            chapter_terms.append({
                                "original": str(t["original"]).strip(),
                                "rus": str(t.get("rus") or "").strip(),
                                "note": str(t.get("note") or "").strip(),
                                "role": "review" if "_reviewed" in fname else "translator",
                            })
                # Готовим вырезание ВСЕХ хвостов (включая битые), но на диск
                # пишем только ПОСЛЕ успешного _count_terms_ahead и экспорта.
                cleaned = content
                for m in reversed(matches):
                    cleaned = cleaned[: m.start()] + cleaned[m.end():]
                cleaned = cleaned.rstrip() + "\n"
                pending_cleanups.append((fpath, rel, cleaned))
                if bad and not chapter_terms:
                    continue
                if chapter_terms:
                    harvested[rel] = chapter_terms

        # Flatten in stable file order. Одинаковый original от переводчика и
        # ревью с РАЗНЫМ rus — не выкидываем молча, а пишем в конфликты:
        # какой вариант верный, решает человек.
        flat: list[dict] = []
        by_key: dict[str, dict] = {}
        conflicts: list[dict] = []
        # Ревью видело полный текст последним — при конфликте его вариант главнее.
        # Порядок: сначала _reviewed-файлы, затем _translated.
        ordered = sorted(harvested, key=lambda r: (0 if "_reviewed" in r else 1, r))
        for rel in ordered:
            for t in harvested[rel]:
                key = t["original"].lower()
                t = dict(t)
                t["source_file"] = rel
                if key not in by_key:
                    by_key[key] = t
                    flat.append(t)
                    continue
                prev = by_key[key]
                if prev["rus"] == t["rus"]:
                    continue
                conflicts.append({
                    "original": t["original"],
                    "kept": {"rus": prev["rus"], "role": prev.get("role"), "file": prev["source_file"]},
                    "dropped": {"rus": t["rus"], "role": t.get("role"), "file": rel},
                })

        # Recurrence gate against the rest of the book (same logic as glossary).
        min_ahead = int(getattr(args, "min_ahead", 0) or 0)
        ahead_stats: dict = {}
        accepted, rejected = flat, []
        if min_ahead > 0 and flat:
            processed = list(harvested.keys())
            originals = [t["original"] for t in flat]
            ahead_stats = _count_terms_ahead(
                epub_path, originals, processed,
                limit=int(getattr(args, "ahead_limit", 0) or 0),
            )
            accepted, rejected = [], []
            for term in flat:
                stat = ahead_stats.get(term["original"], {})
                hits = int(stat.get("count", 0))
                term["ahead_count"] = hits
                term["ahead_chapters"] = stat.get("chapters", [])[:8]
                (accepted if hits >= min_ahead else rejected).append(term)

        export_result = None
        if export_path and accepted:
            export_result = _merge_into_authoritative(export_path, accepted)
        elif export_path:
            export_result = {
                "added": 0,
                "added_count": 0,
                "added_terms": [],
                "note": "no terms passed the recurrence gate",
            }

        for fpath, rel, cleaned in pending_cleanups:
            with open(fpath, "w", encoding="utf-8") as fh:
                fh.write(cleaned)
            cleaned_files.append(rel)

        return {
            "ok": not parse_errors,
            "epub": epub_path,
            "project": project_folder,
            "scanned_translated_files": len(cleaned_files),
            "files_with_terms": len(harvested),
            "cleaned_files": cleaned_files,
            "new_terms": len(flat),
            "terms": accepted,
            "conflicts": conflicts,
            "min_ahead": min_ahead,
            "scanned_ahead": (next(iter(ahead_stats.values()), {})
                              .get("scanned_chapters", 0) if ahead_stats else 0),
            "accepted": len(accepted),
            "rejected_terms": rejected,
            "export": export_result,
            "parse_errors": parse_errors,
        }

    harvest = subparsers.add_parser("harvest-terms", help="Collect <!--NEW_TERMS [...]--> tails appended by the translator after </html>, strip them from translated HTML files, and optionally supplement the authoritative glossary. No API calls.")
    harvest.add_argument("--epub", required=True, help="Source EPUB, used for the recurrence gate (chapters after the harvested ones).")
    harvest.add_argument("--project", required=True)
    harvest.add_argument("--export-to", help="Authoritative glossary JSON to supplement with accepted terms (timestamped .bak first). Without this flag the harvest is report-only.")
    harvest.add_argument("--min-ahead", type=int, default=0, help="Recurrence gate: keep a new term only if it occurs at least N times in the chapters AFTER the harvested ones. 0 (default) disables the gate — a term seen once is still a term, and the API only sees the harvested package.")
    harvest.add_argument("--ahead-limit", type=int, default=0, help="Scan at most N following chapters for the recurrence gate; 0 scans to the end of the book.")
    harvest.set_defaults(func=command_harvest_terms)

    build_epub = subparsers.add_parser("build-epub", help="Build an EPUB by replacing source chapters with translated files.")
    build_epub.add_argument("--epub", required=True)
    build_epub.add_argument("--project", required=True)
    build_epub.add_argument("--output")
    build_epub.add_argument("--provider", help="Use this provider's file suffix.")
    build_epub.add_argument("--suffix", help="Explicit translation_map suffix to select.")
    build_epub.add_argument("--chapter", action="append")
    build_epub.add_argument("--offset", type=int, default=0)
    build_epub.add_argument("--limit", type=int)
    build_epub.add_argument("--strict", action="store_true", help="Fail if any selected source chapter has no translation.")
    build_epub.set_defaults(func=command_build_epub)

    pipeline = subparsers.add_parser("pipeline", help="Run automated end-to-end chapter pipeline (translate -> review -> polish -> verify).")
    _add_common_project_args(pipeline)
    _add_common_run_args(pipeline)
    pipeline.add_argument("--fallback-provider", default="agentrouter", help="Fallback provider when primary fails.")
    pipeline.add_argument("--fallback-model", default="DeepSeek V4 Flash (AR)", help="Fallback model.")
    pipeline.add_argument("--retry-model", default=None, help="Model for retry attempts before fallback (e.g. Gemini 3.8 Flash (Medium)).")
    pipeline.add_argument("--fallback-chain", default=None,
                          help="Ordered fallback steps for translate, comma-separated provider:model "
                               "(e.g. 'boss:DeepSeek V4.1 Flash (Boss),dphn:DeepSeek V4.1 Flash (DPHN)'). "
                               "Overrides single --fallback-provider/--fallback-model.")
    pipeline.add_argument("--review-provider", default=None, help="Provider for review/polish (defaults to primary provider).")
    pipeline.add_argument("--review-model", default=None, help="Model for review/polish (defaults to primary model).")
    pipeline.add_argument("--review-prompt-file", default="config/hundred_reigns_review_prompt.txt", help="Review prompt file.")
    pipeline.add_argument("--polish-prompt-file", default="config/hundred_reigns_polish_prompt.txt", help="Polish prompt file.")
    pipeline.add_argument("--realign-prompt-file", default="config/hundred_reigns_realign_prompt.txt", help="Realign prompt file.")
    pipeline.add_argument('--retries', type=int, default=2, help='Max attempts for primary provider before fallback (default: 2)')
    pipeline.add_argument('--insert-epub', action='store_true', help='Insert finished chapter into RU EPUB')
    pipeline.add_argument('--publish', action='store_true', help='Publish RU EPUB to WebDAV')
    pipeline.add_argument("--timeout", type=int, default=600, help="Stage timeout in seconds.")
    pipeline.add_argument("--verbose", action="store_true", help="Verbose logging.")
    pipeline.set_defaults(func=command_pipeline)

    return parser


def command_realign(args) -> dict:
    """Привести разметку перевода к оригиналу: число <p> строго как в источнике.

    Отдельная стадия после polish (или вместо него, если сетка абзацев поплыла).
    Работает на файлах проекта: берёт `<stem>_translated_<suffix>.(html|xhtml)`,
    сверяет текст «до/после» (модель не имеет права переписывать), пишет
    результат в то же имя при `--apply` либо рядом как `_realigned.html`.
    """
    from . import realign as realign_mod
    from . import review as review_mod

    runtime = HeadlessRuntime()
    app = runtime.bootstrap(include_engine=False)
    try:
        project_folder = _abs_path(args.project)
        epub_path = _abs_path(args.epub)
        pm = _project_manager(project_folder)

        chapters = select_chapters(
            epub_path, pm, mode=args.chapters,
            patterns=args.chapter or [], offset=args.offset, limit=args.limit,
        )
        if not chapters:
            raise CliError("No chapters selected for realign.")
        prompt_path = args.prompt_file or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "config", "default_realign_prompt.txt")
        prompt_template = Path(prompt_path).read_text(encoding="utf-8")

        api_config = _ensure_api_config_initialized()
        saved_settings = app.settings_manager.load_settings() or {}
        provider_id = _resolve_provider(api_config, saved_settings, args.provider)
        model_name, model_config = _resolve_model(
            api_config, provider_id, saved_settings, args.model
        )
        provider_conf = api_config.api_providers().get(provider_id) or {}
        endpoint = review_mod.resolve_endpoint(provider_id, provider_conf, model_config)
        anthropic_transport = review_mod.is_anthropic_provider(
            provider_id, provider_conf, endpoint
        )
        keys = _resolve_api_keys(
            api_config, app.settings_manager, provider_id, saved_settings, args
        )
        headers = review_mod.build_headers(
            provider_id, keys[0] if keys else None, anthropic=anthropic_transport
        )
        model_id = model_config.get("id") or model_name
        suffix = args.suffix or provider_conf.get("file_suffix") or "_translated_ar"
        if not suffix.startswith("_translated_"):
            suffix = f"_translated_{suffix}"

        results = []
        for chapter_rel in chapters:
            stem = os.path.splitext(os.path.basename(chapter_rel))[0]
            src = None
            for ext in (".html", ".xhtml"):
                cand = os.path.join(project_folder, "EPUB", f"{stem}{suffix}{ext}")
                if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                    src = cand
                    break
            if src is None:
                results.append({"chapter": chapter_rel, "ok": False,
                                "status": "missing_file", "suffix": suffix})
                continue
            html_text = Path(src).read_text(encoding="utf-8")
            res = realign_mod.realign_chapter(
                source_epub=epub_path, chapter_rel=chapter_rel,
                translated_html=html_text, prompt_template=prompt_template,
                endpoint=endpoint, headers=headers, model_id=model_id,
                timeout=args.timeout or review_mod.DEFAULT_TIMEOUT,
                anthropic=anthropic_transport,
                verbose=bool(getattr(args, "verbose", False)),
            )
            out_html = res.pop("output", None)
            if res.get("ok") and out_html:
                if args.apply:
                    backup_dir = os.path.join(project_folder, "prerealign_backups")
                    os.makedirs(backup_dir, exist_ok=True)
                    backup = os.path.join(backup_dir, os.path.basename(src) + ".orig")
                    if not os.path.exists(backup):
                        shutil.copy2(src, backup)
                    Path(src).write_text(out_html, encoding="utf-8")
                    res["written"] = src
                else:
                    dst = os.path.join(
                        project_folder, "EPUB",
                        f"{stem}{suffix}_realigned{os.path.splitext(src)[1]}")
                    Path(dst).write_text(out_html, encoding="utf-8")
                    res["written"] = dst
            results.append(res)

        ok = all(r.get("ok") for r in results)
        return {"ok": ok, "command": "realign", "provider": provider_id,
                "model": model_id, "apply": bool(args.apply), "results": results}
    finally:
        runtime.shutdown()


def command_regrid(args) -> dict:
    """Отдельная стадия: привести сетку `<p>` файлов стадии к сетке их входа.

    Модель не вызывается и API-ключи не нужны. Вход стадии — тот же файл ДО
    правки моделью: `prereview_backups/<имя>.orig` (его кладёт `review --apply`),
    либо каталог из `--input-dir`. Ответ модели не выбрасывается: границы
    абзацев входа переносятся на него, текст ответа остаётся байт-в-байт
    прежним (это и есть приёмка — иначе правка отклоняется).

    Зачем отдельной стадией: упавшая по `paragraph_mismatch` стадия теряет ответ
    целиком, и до этой правки единственным лечением был повтор или смена
    провайдера. Здесь сетку можно починить по уже лежащим файлам — в том числе
    задним числом.
    """
    from . import regrid as regrid_mod

    project = _abs_path(args.project)
    epub_dir = os.path.join(project, "EPUB")
    if not os.path.isdir(epub_dir):
        raise CliError(f"нет каталога EPUB в {project}")
    input_dir = _abs_path(args.input_dir) if args.input_dir else os.path.join(
        project, "prereview_backups")
    if not os.path.isdir(input_dir):
        raise CliError(f"нет каталога входа стадии: {input_dir}")

    files = []
    for name in sorted(os.listdir(epub_dir)):
        if not re.match(r"chapter_\d+_translated_.*\.(html|xhtml)$", name):
            continue
        if args.suffix and args.suffix not in name:
            continue
        if args.chapter and not any(pat in name for pat in args.chapter):
            continue
        files.append(name)
    if not files:
        raise CliError(f"в {epub_dir} нет файлов стадии под фильтр")

    backup_dir = os.path.join(project, "regrid_backups")
    results = []
    for name in files:
        out_path = os.path.join(epub_dir, name)
        in_path = None
        for cand in (os.path.join(input_dir, name), os.path.join(input_dir, name + ".orig")):
            if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                in_path = cand
                break
        if in_path is None:
            results.append({"file": name, "ok": False, "status": "no_input",
                            "input_dir": input_dir})
            continue
        out_html = Path(out_path).read_text(encoding="utf-8")
        in_html = Path(in_path).read_text(encoding="utf-8")
        res = regrid_mod.regrid_to_input(out_html, in_html)
        entry = {"file": name, "input": in_path}
        entry.update({k: res.get(k) for k in
                      ("ok", "status", "input_paragraphs", "output_paragraphs",
                       "result_paragraphs", "similarity", "unmatched_boundaries", "note")})
        if args.apply and res.get("ok") and res.get("html") and \
                str(res.get("status", "")).startswith("repaired"):
            os.makedirs(backup_dir, exist_ok=True)
            shutil.copy2(out_path, os.path.join(backup_dir, name + ".orig"))
            Path(out_path).write_text(res["html"], encoding="utf-8")
            entry["written"] = out_path
        results.append(entry)
    return {"ok": all(r.get("ok") for r in results), "command": "regrid",
            "apply": bool(args.apply), "project": project, "input_dir": input_dir,
            "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        with _redirect_internal_stdout_to_stderr():
            payload = args.func(args)
        _write_json(payload, pretty=not args.compact)
        return 0 if payload.get("ok", True) else 1
    except CliError as exc:
        payload = {"ok": False, "error": str(exc)}
        payload.update(exc.payload)
        if getattr(args, "debug", False):
            payload["traceback"] = traceback.format_exc()
        _write_json(payload, pretty=not args.compact)
        return exc.exit_code
    except Exception as exc:
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if getattr(args, "debug", False):
            payload["traceback"] = traceback.format_exc()
        _write_json(payload, pretty=not args.compact)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
