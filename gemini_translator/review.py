"""
Review stage: verify and repair a finished translation against the CN source.

Design notes
------------
This is a separate pipeline stage, not a translation mode. It consumes what
`translate` produced and emits a corrected HTML file per chapter, so a package of
freshly translated chapters can be verified before it is inserted into the book.

Why a dedicated prompt instead of reusing the translation prompt: the translation
prompt is a 900-line literary brief that tells the model how to *write*. Review
needs the opposite framing -- minimal intervention, four defect classes, and an
explicit ban on stylistic rewriting. Mixing the two makes the model re-translate
the chapter, which destroys already-approved wording.

Glossary scoping: only terms whose CN key occurs in the chapter are injected.
Measured on this book, that is a median of 47 entries out of 1773, i.e. ~1.2k
tokens instead of ~60k, and it keeps unrelated `НЕ "..."` prohibitions from
misfiring on words the chapter never uses.

Safety invariant: the paragraph count must survive. A review reply with a
different number of <p> elements is rejected and the chapter is left untouched,
because a merged or split paragraph breaks EPUB assembly and silently changes
the text the user already read.
"""

from __future__ import annotations

import codecs
import html
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_TIMEOUT = 900
ENV_FILE = Path.home() / ".hermes" / ".env"


# ------------------------------------------------------------------ source text

def cn_chapter_text(epub_path: str, chapter_rel: str) -> str:
    """Plain text of one chapter of the CN source EPUB."""
    with zipfile.ZipFile(epub_path) as z:
        names = z.namelist()
        if chapter_rel in names:
            target = chapter_rel
        else:
            base = os.path.basename(chapter_rel)
            matches = [n for n in names if os.path.basename(n) == base]
            if not matches:
                raise FileNotFoundError(f"нет {chapter_rel} в {epub_path}")
            target = matches[0]
        raw = z.read(target).decode("utf-8", "replace")

    paras = []
    for p in re.findall(r"<p[^>]*>(.*?)</p>", raw, re.S):
        t = html.unescape(re.sub(r"<[^>]+>", "", p))
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            paras.append(t)
    return "\n".join(paras)


def _regrid_to_grid(output_html: str, input_html: str) -> dict | None:
    """Вернуть ответ модели с восстановленной сеткой абзацев входа (или None).

    Отдельный модуль `regrid` — детерминированный, без модели: границы абзацев
    входа переносятся на ответ, текст ответа не меняется. None — починить не
    удалось, вызывающий оставляет прежний отказ стадии.
    """
    try:
        from . import regrid as _regrid
    except Exception:  # noqa: BLE001 — стадия не должна падать из-за починки
        return None
    res = _regrid.regrid_to_input(output_html, input_html)
    if not res.get("ok") or not res.get("html"):
        return None
    if count_paragraphs(res["html"]) != count_paragraphs(input_html):
        return None
    return res


def count_paragraphs(html_text: str) -> int:
    return len(re.findall(r"<p[^>]*>", html_text, re.I))


def source_paragraph_count(epub_path: str, chapter_rel: str) -> int:
    """Paragraph count of the RAW source chapter.

    This is the count the book assembly needs: the translated chapter is spliced
    against the source chapter paragraph by paragraph. It is therefore the only
    count a stage may legitimately converge to when the incoming file carries
    torn paragraphs (a `<strong>` split across `<p>` boundaries, `…` fragments).
    """
    with zipfile.ZipFile(epub_path) as z:
        names = z.namelist()
        target = chapter_rel if chapter_rel in names else None
        if target is None:
            base = os.path.basename(chapter_rel)
            matches = [n for n in names if os.path.basename(n) == base]
            if not matches:
                raise FileNotFoundError(f"нет {chapter_rel} в {epub_path}")
            target = matches[0]
        raw = z.read(target).decode("utf-8", "replace")
    return count_paragraphs(raw)


# --------------------------------------------------------------------- glossary

def scope_glossary(glossary: dict[str, dict], cn_text: str,
                   max_terms: int = 400) -> list[dict]:
    """Keep only entries whose CN key actually appears in this chapter."""
    hits = []
    for original, entry in glossary.items():
        if not original:
            continue
        if original in cn_text:
            hits.append({
                "original": original,
                "rus": (entry or {}).get("rus", ""),
                "note": (entry or {}).get("note", ""),
            })
    # Longest keys first: compounds should be read before their components.
    hits.sort(key=lambda e: -len(e["original"]))
    return hits[:max_terms]


def format_glossary(entries: list[dict]) -> str:
    if not entries:
        return "(в этой главе глоссарных терминов не найдено)"
    lines = []
    for e in entries:
        note = f"  — {e['note']}" if e.get("note") else ""
        lines.append(f"{e['original']} = {e['rus']}{note}")
    return "\n".join(lines)


# ----------------------------------------------------------------- provider I/O

def _load_env_pairs(prefix: str) -> dict[str, str]:
    if not ENV_FILE.exists():
        return {}
    out = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(prefix) and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def resolve_endpoint(provider_id: str, provider_conf: dict,
                     model_conf: dict | None = None) -> str:
    if provider_id == "agy" or str((provider_conf or {}).get("handler_class") or "") == "AgyApiHandler":
        return "agy"
    # base_url модели перекрывает провайдерский — ровно как в translate
    # (DeepseekApiHandler.setup_client). Без этого модель, уведённая на свой
    # эндпоинт через model_config.base_url (DPHN: lighthouse.dphn.ai/run/text-v),
    # получала review на api.deepseek.com и 401 на живой ключ.
    base = ((model_conf or {}).get("base_url")
            or (provider_conf or {}).get("base_url") or "")
    if not base:
        raise ValueError(
            f"у провайдера {provider_id} нет base_url — "
            f"стадия review поддерживает только OpenAI-совместимые эндпоинты"
        )
    return base


PLACEHOLDER_KEYS = ("DUMMY", "NONE", "X", "-", "")


ANTHROPIC_VERSION = "2023-06-01"

# Providers whose review stage must speak the Anthropic Messages protocol
# (POST <base_url> /v1/messages, x-api-key header, content[] response) instead
# of the OpenAI /v1/chat/completions shape. justwoker (provider id "hermes")
# sits behind Cloudflare and 403s the OpenAI path, so review/polish must go
# through the same Anthropic endpoint the translate stage uses.
_ANTHROPIC_HANDLERS = {"HermesApiHandler"}


def is_anthropic_provider(provider_id: str, provider_conf: dict | None,
                          endpoint: str = "") -> bool:
    conf = provider_conf or {}
    if str(conf.get("handler_class") or "") in _ANTHROPIC_HANDLERS:
        return True
    return endpoint.rstrip("/").endswith("/v1/messages")


def build_headers(provider_id: str, api_key: str | None,
                  *, anthropic: bool = False) -> dict[str, str]:
    if provider_id == "agy":
        return {}
    headers = {"Content-Type": "application/json"}
    # Placeholder keys are the documented convention for proxy providers
    # (--api-key DUMMY), so they must never win over a real credential.
    real_key = None
    if api_key and api_key.strip().upper() not in PLACEHOLDER_KEYS:
        real_key = api_key.strip()

    if anthropic:
        # Anthropic Messages transport: x-api-key + anthropic-version. The jw
        # proxy injects the real key from JW_API_KEY, so a placeholder is fine.
        headers["x-api-key"] = real_key or "DUMMY"
        headers["anthropic-version"] = ANTHROPIC_VERSION
        return headers

    if provider_id == "gumloop":
        env = _load_env_pairs("GUMLOOP_")
        key = real_key or env.get("GUMLOOP_API_KEY")
        uid = env.get("GUMLOOP_USER_ID")
        if not key or not uid:
            raise ValueError("нужны GUMLOOP_API_KEY и GUMLOOP_USER_ID "
                             "(настройки или ~/.hermes/.env)")
        headers["Authorization"] = f"Bearer {key}"
        headers["x-auth-key"] = uid
        return headers

    headers["Authorization"] = f"Bearer {real_key or 'DUMMY'}"
    return headers


class EmptyContentError(RuntimeError):
    """DS4F выжег бюджет на reasoning и вернул пустой content."""


class SilentModelError(EmptyContentError):
    """Модель не выдала ни одного символа до первого-токен-дедлайна."""


def _call_model_anthropic(endpoint: str, headers: dict, model_id: str,
                          prompt: str, max_tokens: int,
                          timeout: int = DEFAULT_TIMEOUT) -> str:
    """Anthropic Messages transport for review/polish on justwoker (jw).

    STREAMING POST to /v1/messages: jw sits behind Cloudflare with an origin
    timeout ~100s. A non-stream request makes the origin hold the socket until
    the whole completion (review of a full chapter + thinking) is generated —
    that routinely runs past 100s and Cloudflare 524s before the first byte.
    Streaming (like the translate handler) pushes SSE frames immediately, so CF
    sees bytes early and never cuts. Text is accumulated from
    content_block_delta/text_delta frames; thinking frames are ignored.

    Thinking is OFF by default (HERMES_THINKING_BUDGET=0): on a full chapter
    Opus burns minutes of reasoning behind Cloudflare's ~100s origin timeout and
    524s without improving the review. Set HERMES_THINKING_BUDGET=<tokens> to
    re-enable.
    """
    payload = {
        "model": model_id,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }
    try:
        budget = int(os.environ.get("HERMES_THINKING_BUDGET", "0"))
    except (TypeError, ValueError):
        budget = 0
    if budget > 0:
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
    else:
        payload["thinking"] = {"type": "disabled"}

    stream_headers = dict(headers)
    stream_headers["Accept"] = "text/event-stream"
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                                 headers=stream_headers)
    content = ""
    stop_reason = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                ev = chunk.get("type")
                if ev == "content_block_delta":
                    delta = chunk.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        content += delta.get("text") or ""
                elif ev == "message_delta":
                    sr = (chunk.get("delta") or {}).get("stop_reason")
                    if sr:
                        stop_reason = sr
                elif ev == "error":
                    err = chunk.get("error") or {}
                    raise RuntimeError(
                        "SSE error: %s" % err.get("message", data_str))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"нет соединения: {e}")

    if not content:
        raise EmptyContentError(
            "пустой content (stop_reason=%s, max_tokens=%s)" % (stop_reason, max_tokens))
    return content


# Жёсткий запрет инструментов на уровне промпта для agy в review/polish
# Нейтральная формулировка: жёсткое «NO tools / do NOT call any tool» глушит
# agy — на прогоне гл.236 модель (и high, и medium) не выдаёт ни одного символа,
# без директивы отвечает за 76–110 с. Формат ответа задаёт сам промпт, поэтому
# здесь — только напоминание ответить текстом, без запретов восклицанием.
_NO_TOOLS_DIRECTIVE = (
    "\n\nВерни результат ответом в чате: полный HTML главы, "
    "отформатированный согласно правилам выше, без комментариев вокруг.\n"
)


def _feed_stdin(proc, text: str) -> None:
    """Пишем промпт в stdin из отдельного потока.

    Промпт стадии review — ~40 КБ UTF-8, это близко к размеру буфера трубы.
    Запись в главном потоке, пока читается stdout, даёт взаимный дедлок:
    agy ждёт остаток stdin, а мы ждём его stdout.
    """
    try:
        proc.stdin.write(text)
        proc.stdin.close()
    except (BrokenPipeError, ValueError, OSError):
        pass


def _pump_lines(stream, q) -> None:
    """Читаем stdout построчно в очередь; None — конец потока."""
    try:
        for line in stream:
            q.put(line)
    except Exception:
        pass
    finally:
        q.put(None)


def _call_model_agy(model_id: str, prompt: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    _call_model_agy._last_silent = False
    bin_path = shutil.which("agy") or os.path.expanduser("~/.local/bin/agy")
    if not os.path.isfile(bin_path) or not os.access(bin_path, os.X_OK):
        raise RuntimeError(f"agy CLI binary not found at {bin_path}")

    full_prompt = prompt + _NO_TOOLS_DIRECTIVE
    cmd = [bin_path, "--output-format", "stream-json", "--disable-slash-commands"]
    if model_id and model_id != "default":
        cmd.extend(["--model", str(model_id)])

    workdir = tempfile.mkdtemp(prefix="agy_review_work_")
    # 2026-10-26: `subprocess.run` здесь был главной ловушкой. agy отдаёт событие
    # `result` и НЕ завершает процесс: замерено на промпте gl.236 —
    # result на 124 с, процесс жив ещё 156 с и дальше (убит по таймауту).
    # `subprocess.run` ждёт именно выхода процесса, поэтому готовый ответ
    # превращался в `agy timeout after Ns` → провайдер считался упавшим и стадия
    # уходила на boss. Теперь stdout читается построчно и agy гасится сразу
    # после `result`; таймаут остаётся только на ожидание первого ответа.
    proc = None
    collected_text = ""
    final_result = ""
    got_result = False
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workdir,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        threading.Thread(target=_feed_stdin, args=(proc, full_prompt), daemon=True).start()
        q: queue.Queue = queue.Queue()
        threading.Thread(target=_pump_lines, args=(proc.stdout, q), daemon=True).start()
        err_holder: list[str] = []
        threading.Thread(target=lambda: err_holder.append(proc.stderr.read() or ""),
                         daemon=True).start()

        started = time.monotonic()
        # Сколько ждать ПЕРВЫЙ символ ответа. Переопределяется env.
        silent_limit = int(os.environ.get("AGY_FIRST_TOKEN_TIMEOUT", "150"))
        got_any_text = False
        deadline = started + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise RuntimeError(f"agy timeout after {timeout}s")
            try:
                line = q.get(timeout=min(left, 1.0))
            except queue.Empty:
                # «Мёртвая тишина»: agy стартовал (init), но не выдал ни одного
                # символа. На рабочем промпте первый text_delta приходит на
                # ~110 с, а модель-пустышка молчит до конца таймаута (замерено:
                # gemini-3.8-flash-high на промпте гл.236 — 0 символов за 290 с,
                # flash-medium на том же промпте — 7178 символов за 124 с).
                # Поэтому ограничиваем не паузу между токенами, а ВРЕМЯ ДО
                # ПЕРВОГО СИМВОЛА; после первого дельта ждём как раньше.
                # Отдельный класс ошибки: это не «модель устала», а мёртвая
                # модель. cli.execute_stage по нему сразу снижает High -> Medium,
                # не тратя вторую попытку на ту же тишину.
                if not got_any_text and (time.monotonic() - started) > silent_limit:
                    _call_model_agy._last_silent = True
                    raise SilentModelError(
                        f"agy не выдал ни одного символа за {silent_limit}s "
                        f"(модель {model_id}, промпт {len(full_prompt)} симв.) — "
                        f"похоже на нерабочую модель")
                continue
            if line is None:
                break
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("event") == "result":
                res = event.get("result") or {}
                final_result = res.get("response") or ""
                got_result = True
                got_any_text = got_any_text or bool(final_result.strip())
                break
            if event.get("event") == "step_update":
                step = event.get("step_update") or {}
                delta = step.get("text_delta") or ""
                if delta:
                    got_any_text = True
                    collected_text += delta
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        if proc is not None:
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
        shutil.rmtree(workdir, ignore_errors=True)

    content = collected_text if len(collected_text.strip()) >= len(final_result.strip()) else final_result

    if not content:
        err = ""
        if got_result:
            err = " (событие result пустое)"
        raise EmptyContentError(f"пустой ответ agy{err}")
    return content


def _read_openai_sse(resp) -> tuple[str, str | None, int]:
    """Accumulate an OpenAI-style chat/completions SSE stream.

    Returns (content, finish_reason, reasoning_chars). dphn/yandex-style
    providers emit the chain of thought in `delta.reasoning` (not
    `reasoning_content`) — count it for diagnostics, never return it.
    """
    content, reasoning_chars, finish_reason = "", 0, None
    buffer = ""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def _consume_line(raw_line: str) -> bool:
        nonlocal content, reasoning_chars, finish_reason
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            return False
        data_str = line[len("data:"):].strip()
        if data_str == "[DONE]":
            return True
        try:
            piece = json.loads(data_str)
        except json.JSONDecodeError:
            return False
        if not isinstance(piece, dict):
            return False
        for choice in piece.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content += delta["content"]
            reasoning = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning:
                reasoning_chars += len(reasoning)
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
        return False

    while True:
        # read1 возвращает то, что уже пришло (обычно один-два SSE-кадра),
        # не дожидаясь заполнения буфера как resp.read(n).
        chunk = resp.read1(65536)
        if not chunk:
            break
        buffer += decoder.decode(chunk, final=False)
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            if _consume_line(line):
                return content, finish_reason, reasoning_chars

    buffer += decoder.decode(b"", final=True)
    if buffer:
        for line in buffer.splitlines():
            if _consume_line(line):
                return content, finish_reason, reasoning_chars

    return content, finish_reason, reasoning_chars


def call_model(endpoint: str, headers: dict, model_id: str, prompt: str,
               max_tokens: int, timeout: int = DEFAULT_TIMEOUT,
               anthropic: bool = False) -> str:
    if endpoint == "agy":
        return _call_model_agy(model_id, prompt, timeout)
    # justwoker (jw) speaks Anthropic Messages, not OpenAI chat/completions —
    # route it to the dedicated transport.
    if anthropic:
        return _call_model_anthropic(endpoint, headers, model_id, prompt,
                                     max_tokens, timeout)

    # DS4F reasoning drift (2026-09-11): reasoning is now the default upstream
    # and burns the whole max_tokens budget on reasoning_content, leaving an
    # empty content field. Review calls go through this raw path (not the
    # agentrouter handler), so the effort cap must be set here as well.
    # The budget must also cover both reasoning AND content.
    #
    # 2026-09-26: `reasoning_effort: none` alone does NOT stop DS4F reasoning on
    # this proxy — measured on the ch137 polish prompt it still burned 74k
    # reasoning chars and returned empty content (finish_reason=max_tokens) in
    # 91s. Adding `thinking: {"type": "disabled"}` (the same switch the DeepSeek
    # translate handler uses) truly disables it: the identical call answered in
    # 22s with reasoning_chars=0 and full content. Both flags are set.
    #  dphn (lighthouse.dphn.ai) — отличия от DeepSeek-транспорта, проверено
    # на гл.282 (2026-10-26):
    #  1. thinking выключается только `chat_template_kwargs: {thinking: false}`;
    #     `thinking: {type: disabled}` провайдер игнорирует и весь бюджет уходит
    #     в message.reasoning (content=null, finish_reason=length).
    #  2. Cloudflare перед dphn отбивает голый urllib `403 error code: 1010`
    #     (User-Agent запрещён). Подставной UA проходит.
    #  3. thinking можно ВКЛЮЧИТЬ, но reasoning и content делят один max_tokens.
    #     Замер на тексте в 20k: при max_tokens=4000 и budget=3000 модель думает
    #     до упора (reasoning 16954, content=0, finish=length); при
    #     max_tokens=16000 — thinking 8452 токена, content 16582, finish=stop, 27 с.
    #     Поэтому при включённом thinking бюджет ответа удваивается (см. ниже).
    #     `reasoning_budget` — не жёсткий лимит, а пожелание.
    # Текст у dphn приходит в content, когда thinking выключен, поэтому парсер
    # ниже не меняется.
    dphn = "dphn" in str(endpoint).lower()
    # boss (reformboss) — дипсики там думают ПО УМОЛЧАНИЮ и без явного поля
    # отдают content=null, весь текст в reasoning_content; движок читает только
    # content → empty_reply/api_error. Замер на гл.883 (81 абзац):
    #   thinking disabled      pro 93 с 81/81 reason=0 | flash 30 с 81/81 reason=0
    #   chat_template_kwargs   pro 184 с 81/81 reason=11832 | flash 183 с 63/81
    #   reasoning_effort=none  pro 400 Bad Request, flash 56 с
    # BOSS_THINKING повторяет семантику DPHN_THINKING (off по умолчанию;
    # <токены> включает thinking с бюджетом; unlimited — без лимита).
    # boss игнорирует reasoning_effort и понимает только thinking{type,budget_tokens}.
    boss = "reformboss" in str(endpoint).lower() or "boss" in str(endpoint).lower()
    reasoning_off = "deepseek" in str(model_id).lower()
    # DPHN_THINKING=off (дефолт) — thinking выключен: замер на review-пакете
    # гл.327 (21k знаков): off+stream 25–35 с, thinking 106–110 с и reasoning
    # 28–31k знаков при том же по объёму ответе — смысла в нём нет.
    # DPHN_THINKING=<токены> включает thinking и ДОБАВЛЯЕТ бюджет сверху:
    # reasoning тратится из того же max_tokens, и без запаса ответ обрезается
    # (замер: max_tokens=8000 + thinking обрезался по length, 16000 хватило).
    # DPHN_THINKING=unlimited — thinking БЕЗ ограничения: ни reasoning_effort,
    # ни reasoning_budget не шлём (dphn отвечает 400 на reasoning_effort, и
    # reasoning_budget — только пожелание), а max_tokens поднимаем до потолка,
    # чтобы размышления не съели ответ (reasoning и content делят один лимит).
    DPHN_MAX_TOKENS_UNLIMITED = 1_000_000
    dphn_thinking = 0
    dphn_unlimited = False
    if dphn:
        raw_think = str(os.environ.get("DPHN_THINKING", "off")).strip().lower()
        if raw_think in ("unlimited", "unbounded", "inf", "-1"):
            dphn_unlimited = True
        elif raw_think not in ("off", "0", "none", "false", ""):
            try:
                dphn_thinking = max(256, int(raw_think))
            except ValueError:
                dphn_thinking = 2048
    boss_thinking = 0
    boss_unlimited = False
    if boss:
        raw_think = str(os.environ.get("BOSS_THINKING", "off")).strip().lower()
        if raw_think in ("unlimited", "unbounded", "inf", "-1"):
            boss_unlimited = True
        elif raw_think not in ("off", "0", "none", "false", ""):
            try:
                boss_thinking = max(256, int(raw_think))
            except ValueError:
                boss_thinking = 4096
    payload = {
        "model": model_id,
        # запас — сам бюджет thinking плюс 50% (reasoning перебирает пожелание)
        "max_tokens": (DPHN_MAX_TOKENS_UNLIMITED if (dphn_unlimited or boss_unlimited) else
                       max_tokens + ((dphn_thinking or boss_thinking) * 3 // 2
                                     if (dphn_thinking or boss_thinking) else 0)),
        "messages": [{"role": "user", "content": prompt}],
    }
    if dphn:
        if dphn_unlimited:
            payload["chat_template_kwargs"] = {"thinking": True}
        elif dphn_thinking:
            payload["reasoning_effort"] = "low"
            payload["chat_template_kwargs"] = {"thinking": True,
                                               "reasoning_budget": dphn_thinking}
        else:
            payload["reasoning_effort"] = "none"
            payload["chat_template_kwargs"] = {"thinking": False}
    elif boss:
        if boss_unlimited:
            payload["thinking"] = {"type": "enabled"}
        elif boss_thinking:
            payload["thinking"] = {"type": "enabled", "budget_tokens": boss_thinking}
        else:
            payload["thinking"] = {"type": "disabled"}
    elif reasoning_off:
        payload["reasoning_effort"] = "none"
        payload["thinking"] = {"type": "disabled"}

    # claude-транспорт шлёт stream: True по той же причине: шлюз (Cloudflare)
    # рвёт нестриминговый ответ дольше ~100 с — 524 не дождавшись байт.
    # boss при включённом thinking отвечает дольше 100 с (замер: 184 с), так что
    # с thinking тоже стримим.
    stream = bool(dphn) or bool(boss_thinking or boss_unlimited)
    if stream:
        payload["stream"] = True

    req_headers = dict(headers)
    if dphn:
        req_headers["User-Agent"] = "curl/8.5.0"
    if stream:
        req_headers["Accept"] = "text/event-stream"
    content, finish_reason, reasoning_chars = "", None, 0
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                                 headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if stream:
                content, finish_reason, reasoning_chars = _read_openai_sse(r)
            else:
                payload = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"нет соединения: {e}")

    # --- нестриминговый путь: у стриминга content/finish_reason/reasoning_chars
    # уже заполнены _read_openai_sse, перезаписывать их нельзя.
    if not stream:
        content, finish_reason, reasoning_chars = "", None, 0
        choices = payload.get("choices") or []
        if not choices:
            raise RuntimeError(f"пустой ответ: {json.dumps(payload)[:300]}")
        choice = choices[0]
        content = (choice.get("message") or {}).get("content") or ""
        finish_reason = choice.get("finish_reason")
        msg = choice.get("message") or {}
        reasoning_chars = len(msg.get("reasoning_content") or msg.get("reasoning") or "")
    if not content:
        # DS4F drift (2026-09-19): reasoning is emitted even with
        # reasoning_effort=none and consumes the whole max_tokens budget, so
        # content comes back empty with finish_reason=max_tokens. Report that
        # plainly instead of letting it surface as a nameless empty_reply.
        # dphn называет поле `reasoning` (не `reasoning_content`) — SSE-парсер
        # считает его отдельно.
        raise EmptyContentError(
            "пустой content (finish_reason=%s, reasoning_chars=%d, max_tokens=%s)"
            % (finish_reason, reasoning_chars, max_tokens))
    return content


# --------------------------------------------------------------- reply cleaning

def extract_html(reply: str) -> str:
    """Strip markdown fences and leading prose the model may have added."""
    text = reply.strip()
    fenced = re.search(r"```(?:html)?\s*(.+?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    # Drop anything before the first tag so a stray preamble cannot leak in.
    first = re.search(r"<(?:\?xml|!DOCTYPE|html|body|div|h1|p)\b", text, re.I)
    if first:
        text = text[first.start():]
    return text.strip()


def review_package(*, cn_epub: str, chapters: list[str], project_folder: str,
                   pm, suffix: str | None, glossary: dict[str, dict],
                   prompt_template: str, endpoint: str, headers: dict,
                   model_id: str, project_rules: str = "",
                   timeout: int = DEFAULT_TIMEOUT,
                   anthropic: bool = False,
                   boundary_marker: str = "===== CHAPTER {n} =====",
                   max_chars: int = 45000,
                   para_check: str = "on") -> list[tuple[str, dict]]:
    """Review several consecutive chapters in ONE model call.

    The model gets every chapter's CN source and translated HTML in a single
    request, separated by `boundary_marker`; the reply is split on the same
    markers and each slice runs through the same paragraph invariant as a
    single-chapter review. Falls back to per-chapter results with `ok: False`
    when a chapter file is missing or the reply cannot be split cleanly —
    the caller may then re-run those chapters individually.
    """
    from .cli import CliError

    # ---- collect inputs (same suffix lookup as build_epub)
    items = []
    for chapter_rel in chapters:
        versions = pm.get_versions_for_original(chapter_rel) or {}
        rel_path = None
        if suffix:
            for s, rel in versions.items():
                if s == suffix or s.endswith(suffix.replace("_translated", "")):
                    rel_path = rel
                    break
        if not rel_path:
            cand = [rel for s, rel in versions.items()
                    if "_translated_" in rel and "reviewed" not in rel]
            rel_path = sorted(cand)[0] if cand else None
        if not rel_path:
            items.append((chapter_rel, None, None))
            continue
        src_file = os.path.join(project_folder, rel_path)
        if not os.path.exists(src_file):
            items.append((chapter_rel, None, None))
            continue
        items.append((chapter_rel, src_file, Path(src_file).read_text(encoding="utf-8")))

    usable = [(c, f, t) for c, f, t in items if t is not None]
    if len(usable) < 2:
        return [(c, {"chapter": c, "ok": False, "status": "no_translation",
                     "source_file": f}) for c, f, t in items]

    # ---- one prompt for the whole package
    src_blocks, out_blocks, total_chars = [], [], 0
    for chapter_rel, _f, html_text in usable:
        cn_text = cn_chapter_text(cn_epub, chapter_rel)
        src_blocks.append(boundary_marker.format(n=chapter_rel) + "\n" + cn_text)
        out_blocks.append(boundary_marker.format(n=chapter_rel) + "\n" + html_text)
        total_chars += len(cn_text) + len(html_text)
    if total_chars > max_chars:
        return [(c, {"chapter": c, "ok": False, "status": "package_too_large",
                     "chars": total_chars, "source_file": f}) for c, f, t in items]

    joined_cn = "\n".join(src_blocks)
    entries = scope_glossary(glossary, joined_cn)
    paras_src = {c: count_paragraphs(t) for c, _f, t in usable}
    paras_en = {}
    for c, _f, _t in usable:
        try:
            paras_en[c] = source_paragraph_count(cn_epub, c)
        except Exception:
            paras_en[c] = paras_src[c]

    # Замена ОДНИМ проходом: иначе "{source}" (подстрока "{source_paras}")
    # вставил бы весь оригинал внутри строки словаря счётчиков.
    values = {"{glossary}": format_glossary(entries),
              "{rules}": project_rules or "(дополнительных правил нет)",
              "{source_paras}": json.dumps(paras_en, ensure_ascii=False),
              "{source}": joined_cn,
              "{input_paras}": json.dumps(paras_src, ensure_ascii=False),
              "{text}": "\n".join(out_blocks)}
    prompt = re.sub(r"\{(?:glossary|rules|source_paras|source|input_paras|text)\}",
                    lambda m: values[m.group(0)], prompt_template)

    budget = min(60000, max(28000, total_chars))
    last_error, reply = None, None
    for _attempt in range(3):
        try:
            reply = call_model(endpoint, headers, model_id, prompt, budget,
                               timeout, anthropic=anthropic)
            break
        except SilentModelError as exc:
            return [(c, {"chapter": c, "ok": False, "status": "silent_model",
                         "error": str(exc), "source_file": f}) for c, f, t in items]
        except EmptyContentError as exc:
            last_error = exc
            continue
        except Exception as exc:
            return [(c, {"chapter": c, "ok": False, "status": "api_error",
                         "error": str(exc), "source_file": f}) for c, f, t in items]
    if reply is None:
        return [(c, {"chapter": c, "ok": False, "status": "api_error",
                     "error": "3 попытки: %s" % last_error, "source_file": f}) for c, f, t in items]

    # Маркеры режем ДО extract_html: он срезает всё до первого HTML-тега и
    # съел бы заголовок первой главы вместе с маркером.
    marker_re = re.compile(r"^\s*" + re.escape(boundary_marker).replace(re.escape("{n}"), r"(.+?)") + r"\s*$", re.M)
    marks = list(marker_re.finditer(reply))
    found = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(reply)
        found[m.group(1).strip()] = reply[m.end():end]

    results = []
    for chapter_rel, src_file, html_text in items:
        if html_text is None:
            results.append((chapter_rel, {"chapter": chapter_rel, "ok": False,
                                          "status": "no_translation", "source_file": src_file}))
            continue
        body = found.get(chapter_rel)
        if body is None:
            results.append((chapter_rel, {"chapter": chapter_rel, "ok": False,
                                          "status": "package_split_failed", "source_file": src_file}))
            continue
        body = extract_html(body)
        out_paras = count_paragraphs(body)
        if out_paras == 0:
            # Модель стартовала, но не выдала ни символа — это мёртвая модель,
            # а не «пустой ответ». cli.execute_stage снижает High -> Medium по
            # статусу silent_model, не тратя вторую попытку на ту же тишину.
            silent = bool(getattr(_call_model_agy, "_last_silent", False))
            results.append((chapter_rel, {"chapter": chapter_rel, "ok": False,
                                          "status": "silent_model" if silent else "empty_reply",
                                          "source_file": src_file}))
            continue
        src_p, en_p = paras_src[chapter_rel], paras_en[chapter_rel]
        grid_fix = None
        if para_check != "off" and out_paras != src_p and out_paras != en_p:
            # Ответ НЕ выбрасываем: сетка входа переносится на него (regrid).
            grid_fix = _regrid_to_grid(body, html_text)
            if grid_fix is None:
                results.append((chapter_rel, {"chapter": chapter_rel, "ok": False,
                                              "status": "paragraph_mismatch",
                                              "source_paragraphs": src_p,
                                              "review_paragraphs": out_paras,
                                              "en_paragraphs": en_p,
                                              "source_file": src_file}))
                continue
            body = grid_fix["html"]
            out_paras = count_paragraphs(body)
        counts_match = out_paras == src_p
        changed = body.strip() != html_text.strip()
        edits = diff_paragraphs(html_text, body) if (changed and counts_match) else []
        results.append((chapter_rel, {"chapter": chapter_rel, "ok": True,
                                      "status": "changed" if changed else "unchanged",
                                      "package": len(usable),
                                      "source_paragraphs": src_p,
                                      "review_paragraphs": out_paras,
                                      "en_paragraphs": en_p,
                                      "merged_paragraphs": src_p - out_paras if out_paras < src_p else 0,
                                      "grid_repaired": ({k: v for k, v in grid_fix.items()
                                                         if k != "html"} if grid_fix else None),
                                      "glossary_terms": len(entries),
                                      "edit_count": len(edits),
                                      "edits": edits,
                                      "source_file": src_file,
                                      "html": body}))
    return results


# ------------------------------------------------------------------ single pass

def paragraph_texts(html_text: str) -> list[str]:
    """Plain text of each <p>, in document order."""
    out = []
    for m in re.findall(r"<p[^>]*>(.*?)</p>", html_text, re.S):
        t = html.unescape(re.sub(r"<[^>]+>", "", m))
        out.append(re.sub(r"\s+", " ", t).strip())
    return out


def diff_paragraphs(before_html: str, after_html: str,
                    max_chars: int = 400) -> list[dict]:
    """Per-paragraph edit list, so the user can rule on each change.

    Compared as plain text rather than raw HTML so that tag-level noise does not
    show up as an edit; the paragraph-count invariant guarantees the two lists
    line up index for index.
    """
    a = paragraph_texts(before_html)
    b = paragraph_texts(after_html)
    edits = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            edits.append({
                "paragraph": i,
                "before": x[:max_chars],
                "after": y[:max_chars],
            })
    return edits


def review_chapter(*, cn_epub: str, chapter_rel: str, translated_html: str,
                   glossary: dict[str, dict], prompt_template: str,
                   endpoint: str, headers: dict, model_id: str,
                   project_rules: str = "",
                   timeout: int = DEFAULT_TIMEOUT,
                   anthropic: bool = False,
                   para_check: str = "on") -> dict:
    """Review one chapter. Returns a result dict; never raises on model issues."""
    cn_text = cn_chapter_text(cn_epub, chapter_rel)
    entries = scope_glossary(glossary, cn_text)
    src_paras = count_paragraphs(translated_html)
    # The source chapter's own count — the target a torn input may converge to.
    try:
        en_paras = source_paragraph_count(cn_epub, chapter_rel)
    except Exception:
        en_paras = src_paras

    prompt = prompt_template
    for key, value in (("{glossary}", format_glossary(entries)),
                       ("{rules}", project_rules or "(дополнительных правил нет)"),
                       ("{source}", cn_text),
                       ("{input_paras}", str(src_paras)),
                       ("{source_paras}", str(en_paras)),
                       ("{text}", translated_html)):
        if key in prompt:
            prompt = prompt.replace(key, value)

    # Output must fit the whole chapter HTML with headroom; a tight cap
    # truncates the reply and the paragraph guard then rejects a valid review.
    # DS4F (2026-09-19) emits 70k+ chars of reasoning per full chapter even with
    # reasoning_effort=none, i.e. ~20-25k tokens BEFORE any content: at the old
    # cap (len/2 ≈ 23k) the model returns empty content with
    # finish_reason=max_tokens.
    # Gl.85 (2026-09-20, measured): the opposite cap is just as bad — at 64k the
    # same prompt burns 198-205k reasoning chars and returns empty content,
    # while at 24k the identical call answers in 34s with reasoning_chars=0
    # (content 9.4k tokens). So the cap is held near 24k, and an overrun is
    # retried: the failure is not deterministic (gl.85 review passed on the 3rd
    # attempt, polish on the 2nd, same input).
    budget = min(24000, max(16000, len(translated_html)))

    # One call per attempt, no re-ask for paragraph counts (a torn input never
    # reaches this stage: the hr pipeline repairs it deterministically with
    # skills/.../hundred-reigns-mt/scripts/repair_tears.py).
    last_error = None
    reply = None
    for _attempt in range(3):
        try:
            reply = call_model(endpoint, headers, model_id, prompt, budget,
                               timeout, anthropic=anthropic)
            break
        except SilentModelError as exc:
            return {"chapter": chapter_rel, "ok": False, "status": "silent_model",
                    "error": str(exc), "glossary_terms": len(entries)}
        except EmptyContentError as exc:
            last_error = exc
            continue
        except Exception as exc:
            return {"chapter": chapter_rel, "ok": False, "status": "api_error",
                    "error": str(exc), "glossary_terms": len(entries)}
    if reply is None:
        return {"chapter": chapter_rel, "ok": False, "status": "api_error",
                "error": "3 попытки: %s" % last_error, "glossary_terms": len(entries)}

    cleaned = extract_html(reply)
    out_paras = count_paragraphs(cleaned)

    if not cleaned or out_paras == 0:
        return {"chapter": chapter_rel, "ok": False, "status": "empty_reply",
                "glossary_terms": len(entries), "reply_head": reply[:200]}

    # Paragraph count is the one invariant EPUB assembly depends on: the count
    # must be the incoming file's, or — when the input arrived torn (extra <p>
    # from split tags, `…` fragments) — the source chapter's own count, which is
    # what assembly splices against. Growth past the input is always rejected.
    merged = src_paras - out_paras if out_paras < src_paras else 0
    grid_fix = None
    if para_check != "off" and out_paras != src_paras and out_paras != en_paras:
        # Ответ НЕ выбрасываем: границы абзацев входа переносятся на него
        # детерминированно (regrid), правки модели при этом остаются целыми.
        # Так закрывается обычный случай «модель склеила пару абзацев».
        grid_fix = _regrid_to_grid(cleaned, translated_html)
        if grid_fix is None:
            return {"chapter": chapter_rel, "ok": False,
                    "status": "paragraph_mismatch",
                    "source_paragraphs": src_paras, "review_paragraphs": out_paras,
                    "en_paragraphs": en_paras,
                    "glossary_terms": len(entries)}
        cleaned = grid_fix["html"]
        out_paras = count_paragraphs(cleaned)
        merged = src_paras - out_paras if out_paras < src_paras else 0

    counts_match = out_paras == src_paras
    changed = cleaned.strip() != translated_html.strip()
    edits = diff_paragraphs(translated_html, cleaned) if (changed and counts_match) else []
    if grid_fix is not None:
        grid_fix = {k: v for k, v in grid_fix.items() if k != "html"}
    return {"chapter": chapter_rel, "ok": True,
            "status": "changed" if changed else "unchanged",
            "source_paragraphs": src_paras, "review_paragraphs": out_paras,
            "en_paragraphs": en_paras, "merged_paragraphs": merged,
            "grid_repaired": grid_fix,
            "glossary_terms": len(entries),
            "cn_chars": len(cn_text),
            "edit_count": len(edits),
            "edits": edits,
            "html": cleaned}
