# AGENTS.md — translatorFork_MOD

Форк движка перевода EPUB (`bizneskind-droid/translatorFork_MOD`), используется в связке с оркестратором `~/projects/bookpipe`.

## Карта живых модулей (headless CLI и пайплайн)

**Точки входа и стадии:**
- `translator_cli.py` → `gemini_translator/cli.py` (~2476 строк) — headless CLI (`status`, `plan`, `translate`, `review`, `realign`, `regrid`, `glossary`, `harvest-terms`, `build-epub`, `pipeline`); JSON в `stdout`, логи в `stderr`.
- `gemini_translator/review.py` — прямые HTTP-вызовы (OpenAI/Anthropic) для `review` и `polish` (поглавно и пакетами до 45 000 символов), сверка `<p>` и автовызов `regrid`.
- `gemini_translator/regrid.py` — детерминированное восстановление сетки `<p>` ответа по входу стадии без LLM (`MIN_SIMILARITY = 0.90`).
- `gemini_translator/realign.py` (+ `utils/realign.py`) — модельный реалайнер `<p>`-сетки к оригиналу с проверкой `same_text` и фоллбэком `merge_fragments`.
- `gemini_translator/glossary_pairs.py` — параллельные главы CN/RU EPUB + морфологическая фильтрация (`pymorphy3`) для `glossary`.

**Ядро перевода и воркеры (`gemini_translator/core/`):**
- `translation_engine.py`, `worker.py`, `task_manager.py` — сессия перевода, воркер, потокобезопасная очередь.
- `glossary_pipeline.py`, `consistency_engine.py` — извлечение и консистентность глоссария.
- `worker_helpers/` — `prompt_builder.py`, `response_parser.py`, `error_analyzer.py`, `rpm_limiter.py`, `task_factory.py`.
- `worker_helpers/taskers/` — `epub_single_file_processor.py`, `epub_batch_processor.py`, `epub_chunk_processor.py`, `glossary_batch_processor.py`, `raw_text_processor.py`.

**API и конфиги:**
- `gemini_translator/api/` (`base.py`, `config.py`, `errors.py`, `factory.py`, `managers.py`) и `api/handlers/` (`gemini.py`, `deepseek.py`, `openrouter.py` [также `neuroapi`, `boss`, `tokenharbor`], `hermes.py` [Anthropic Messages], `agy.py`, `agentrouter.py`, `local.py` и др.).
- `config/api_providers.json` — провайдеры, модели, лимиты и `file_suffix`.
- `config/default_prompt.txt`, `config/default_sequential_prompt.txt`, `config/review_prompt.txt`, `config/default_polish_prompt.txt`, `config/default_realign_prompt.txt`, `config/default_glossary_prompt.txt` — универсальные стандартные промпты стадий (единая типографика `—`, контракт `<p>` 1-в-1, поддержка пакетных маркеров в `review`/`polish`); `config/internal_prompts.json`, `config/consistency_prompts.json` и книжные профили (`hundred_reigns_*`, `pow_*`, `my_divine_diary_*`).

## Куда НЕ лезть при CLI-задачах

Не читать и не трогать без явного запроса:
- `gemini_reader_v3.py` (9157 строк) — TTS/аудио/видео-ридер.
- `gemini_translator/ui/` (PyQt6 GUI), `main.py`, `main_translator_only.py`.
- `ranobelib/` — GUI/Node-загрузчик глав.
- `*.spec`, `build*.bat`, `build*.sh`, `docs/`.

## Контракт с `bookpipe` (не ломать)

- `bookpipe` вызывает `uv run --directory ~/projects/translatorFork_MOD python translator_cli.py --compact <cmd> ...` и парсит JSON из `stdout` (код возврата `0` при `payload["ok"]` истинном, иначе `1`).
- Суффиксы переведённых файлов из `config/api_providers.json`: `_translated_{gemini,dp,openrouter,hf,local,neuro,ar,qoder,gl,hmgl,g61gl,agy,boss,th}.html`.
- Статусы `review.py` (`results[].status`): `changed`, `unchanged`, `silent_model` (`SilentModelError` не ретраится и сразу доходит до `cli.py`/`bookpipe`), `empty_reply`, `api_error`, `paragraph_mismatch`, `package_too_large`, `package_split_failed`, `no_translation`, `missing_file`.
- `harvest-terms` валидирует `--epub`/`--export-to` и завершает экспорт до удаления `<!--NEW_TERMS [...]-->` из HTML; возвращает `added`, `added_count`, `added_terms`, `terms` (только `accepted`), `rejected_terms`, `conflicts[]` и `conflict_count`.
- `review --apply` / `regrid --apply` / `realign --apply` перезаписывают файлы на месте с бэкапом в `prereview_backups/` / `regrid_backups/` / `prerealign_backups/`.

## Окружение и тесты

В `.venv` установлен `pytest` (Python 3.11):

```bash
# Быстрый прогон ключевых CLI/пайплайн-тестов без API
.venv/bin/pytest -q \
  tests/test_regrid.py \
  tests/test_glossary_pairs.py \
  tests/test_realign.py \
  tests/test_glossary_pipeline.py \
  tests/test_epub_json_pipeline.py \
  tests/test_response_parser_batch.py \
  tests/test_pack_a_fixes.py \
  tests/test_pack_b_fixes.py \
  tests/test_pack_c_core.py \
  tests/test_pack_c_api.py

# Общий прогон (часть интеграционных тестов может требовать внешние файлы/ключи)
.venv/bin/pytest -q tests/
```

## Граф кодовой базы (`graphify-out/`)

- В корне собран граф `graphify-out/graph.json` (AST + семантика по `AGENTS.md`/промптам; UI, `gemini_reader_v3.py`, `main*.py`, `ranobelib/`, `docs/` исключены через `.graphifyignore`).
- При вопросах по архитектуре, связям и контрактам сначала запрашивать граф: `graphify query "<вопрос>" --graph graphify-out/graph.json` (или `path` / `explain` / `affected`), затем сверять ключевые места с живым кодом.
- После правок Python-кода обновлять AST без LLM: `graphify update .` (семантический слой и названия сообществ сохраняются).
- После заметных правок `AGENTS.md` или промптов в `config/` обновлять семантический слой по `/home/almaz/.hermes/skills/graphify/SKILL.md` + `references/extraction-spec.md` (в T3 Code / `agy` — делегировать на `antigravity_2`).

## Гигиена git и крупных апдейтов

- Все правки коммитить в `main`; не плодить `.bak*`, `local-patches/` и кэши (`nltk_data/`, `pow/`, `graphify-out/` уже в `.gitignore`).
- **Обновлять этот `AGENTS.md` в том же коммите** при любом изменении архитектуры, карты модулей, CLI/статус-контрактов или набора тестов.
- Для крупных апдейтов на несколько сессий или затрагивающих `bookpipe` заводи короткий `docs/plans/<задача>.md` (цель / затронутые файлы / чеклист `[x]`/`[ ]`).
