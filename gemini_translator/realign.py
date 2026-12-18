"""
Realign stage: structural alignment of a finished translation to its source.

Why it exists
-------------
Assembly splices a translated chapter against the source chapter paragraph by
paragraph, so the <p> count and the boundaries must match the source. Rule-based
repair (`repair_paragraphs.py` in bookpipe) fixes the mechanical cases — a torn
`…` fragment, a merged speech pair, an empty `<p>` — and needs no model. It does
not fix the semantic cases: the model translated two source paragraphs into one,
or split one into two at a place rules cannot see. For those the only reliable
tool is a model that reads both texts.

Division of labour
------------------
1. `same_text` — the reply must carry the same text modulo whitespace. A model
   that "improves" a phrase here silently rewrites already-approved wording, so
   that reply is discarded and the file is left untouched.
2. Count must land exactly on the source count; partial fixes are rejected.
3. Deterministic fallback (`merge_fragments`) handles a surviving off-by-N when
   the reply is otherwise sound: fragments shorter than FRAGMENT_CHARS that sit
   next to a neighbour are glued into it. This mirrors what the rules already
   accept, so it never invents content.

The stage is per chapter, one call each: a package would mix the boundary
markers of two different conventions (chapter headers) and make the count
check ambiguous.
"""

from __future__ import annotations

import html
import json
import re
import zipfile

from . import review as rv

#: Короче — это обрывок, а не абзац: многоточие, «Шутка», оторванная реплика.
FRAGMENT_CHARS = 50
_P_PARTS = re.compile(r"^(\s*<p\b[^>]*>)(.*?)(</p\s*>\s*)$", re.S | re.I)
_P_SELF = re.compile(r"^(\s*<p\b[^>]*?)\s*/>(\s*)$", re.S | re.I)


def _norm_text(html_text: str) -> str:
    """Текст для сверки «не переписал ли модель» — без тегов и пробелов."""
    body = html_text[html_text.find("<body"):] if "<body" in html_text else html_text
    body = re.sub(r"<h[1-6][^>]*>.*?</h[1-6]>", " ", body, flags=re.S | re.I)
    return re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", body)))


def same_text(before: str, after: str) -> bool:
    return bool(_norm_text(after)) and _norm_text(before) == _norm_text(after)


def boundaries_follow_source(after_html: str, src_plain: list[str]) -> bool:
    """Совпадают ли ДЛИНЫ абзацев перевода с длинами абзацев оригинала.

    Оригинал на другом языке, поэтому сравнивать текст нельзя — но профиль
    длин переживает перевод: машинный перевод распределяет мысль по тем же
    блокам, что и автор. Если модель «сдвинула» сетку (слила пару абзацев в
    одном месте и разбила в другом), счёт сходится, а профиль — нет.

    Сравнение идёт по медианному отношению длин: каждую пару нормируем на
    отношение медиан, длинный абзац оригинала должен остаться длинным.
    Допуск намеренно грубый (короткие абзацы не считаем) — это фильтр грубых
    сдвигов, не оценка качества перевода.
    """
    after = [_norm_text(p) for p in
             re.findall(r"<p\b[^>]*>(?:(?!</p>).)*?</p>", after_html, re.S)]
    if len(after) != len(src_plain):
        return False
    pairs = [(len(a), len(b)) for a, b in zip(after, src_plain)
             if len(a) >= 40 and len(b) >= 8]
    if len(pairs) < 5:
        return True                     # не на чем проверять — не блокируем
    ratios = sorted(la / lb for la, lb in pairs)
    k = ratios[len(ratios) // 2]
    off = sum(1 for la, lb in pairs if not (0.45 <= (la / lb) / k <= 2.2))
    return off <= max(2, len(pairs) // 10)


def _p_spans(html_text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in
            re.finditer(r"<p\b[^>]*>(?:(?!</p>).)*?</p>|<p\b[^>]*/>", html_text, re.S)]


def _plain(p_html: str) -> str:
    """Текст абзаца с сохранёнными сущностями (&nbsp; — это символ, не тег)."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", p_html)).strip()


def _split_p_tag(p_html: str) -> tuple[str, str, str] | None:
    m = _P_PARTS.match(p_html)
    if m:
        return m.group(1), m.group(2), m.group(3)
    m_self = _P_SELF.match(p_html)
    if m_self:
        return f"{m_self.group(1)}>", "", f"</p>{m_self.group(2)}"
    return None


def _merge_pair(first_html: str, second_html: str) -> str:
    a = _split_p_tag(first_html)
    b = _split_p_tag(second_html)
    if a is None or b is None:
        return first_html + second_html
    body = " ".join(part for part in (a[1].rstrip(), b[1].lstrip()) if part)
    return f"{a[0]}{body}{a[2]}"


def merge_fragments(html_text: str, target: int) -> str:
    """Детерминированно свести число абзацев к `target`, склеивая обрывки.

    Склеивается только короткий абзац (<= FRAGMENT_CHARS) с соседом: текста не
    меняется, граница уходит. Длинные абзацы не трогаем — там нужна модель.
    Возвращает исходный текст, если свести не удалось; решение принимает
    вызывающий (сверяет счёт и `same_text`).
    """
    spans = _p_spans(html_text)
    paras = [html_text[a:b] for a, b in spans]
    if len(paras) <= target:
        return html_text

    texts = [_plain(p) for p in paras]
    # Хвост абзаца бывает короче обрывка (пустой `&nbsp;`, усечённый разрыв) —
    # его тоже можно убрать без потери текста.
    frag = lambda i: len(texts[i]) <= FRAGMENT_CHARS
    # От коротких к длинным: обрывок — самый безопасный кандидат на склейку.
    order = sorted(range(len(paras)), key=lambda i: (len(texts[i]), i))
    keep = [True] * len(paras)          # False — абзац ушёл в соседа
    merged: dict[int, str] = {}         # индекс абзаца -> новый HTML
    count = len(paras)
    for i in order:
        if count <= target:
            break
        if not keep[i] or i in merged:
            continue
        left = next((k for k in range(i - 1, -1, -1) if keep[k]), None)
        right = next((k for k in range(i + 1, len(paras)) if keep[k]), None)
        # Длинный абзац трогаем только в крайнем случае: другого пути к цели нет.
        defer = (
            (frag(left) and left not in merged)
            if left is not None
            else (frag(right) and right not in merged)
            if right is not None
            else False
        )
        if not frag(i) and count - 1 >= target and defer:
            continue
        a = left if left is not None else right
        if a is None:
            continue
        target_html = merged.get(a, paras[a])
        if a > i:                       # обрывок первый: <p>…</p><p>сосед</p>
            merged[a] = _merge_pair(paras[i], target_html)
            keep[i] = False
        else:                           # сосед первый: <p>сосед</p><p>…</p>
            merged[a] = _merge_pair(target_html, paras[i])
            keep[i] = False
        count -= 1

    if count > target:
        return html_text
    parts, pos = [], 0
    for k, (a, b) in enumerate(spans):
        parts.append(html_text[pos:a])
        if k in merged:
            parts.append(merged[k])
        elif keep[k]:
            parts.append(paras[k])
        pos = b
    parts.append(html_text[pos:])
    return "".join(parts)


def source_text(epub_path: str, chapter_rel: str) -> tuple[str, int]:
    """Текст оригинала (с тегами, для промпта) и число <p> в нём."""
    with zipfile.ZipFile(epub_path) as z:
        names = z.namelist()
        target = chapter_rel if chapter_rel in names else None
        if target is None:
            base = chapter_rel.rsplit("/", 1)[-1]
            hits = [n for n in names if n.rsplit("/", 1)[-1] == base]
            if not hits:
                raise FileNotFoundError(f"нет {chapter_rel} в {epub_path}")
            target = hits[0]
        raw = z.read(target).decode("utf-8", "replace")
    return raw, rv.count_paragraphs(raw)


def source_plain(epub_path: str, chapter_rel: str) -> list[str]:
    """Тексты абзацев оригинала (по одному на <p>) — для сверки с переводом."""
    raw, _ = source_text(epub_path, chapter_rel)
    return [_norm_text(p) for p in re.findall(r"<p\b[^>]*>(?:(?!</p>).)*?</p>", raw, re.S)]


def realign_chapter(*, source_epub: str, chapter_rel: str, translated_html: str,
                    prompt_template: str, endpoint: str, headers: dict,
                    model_id: str, timeout: int = rv.DEFAULT_TIMEOUT,
                    anthropic: bool = False, verbose: bool = False) -> dict:
    """Один вызов модели, который сводит число абзацев к оригиналу."""
    src_html, src_paras = source_text(source_epub, chapter_rel)
    in_paras = rv.count_paragraphs(translated_html)
    base = {"chapter": chapter_rel, "source_paragraphs": src_paras,
            "input_paragraphs": in_paras}
    src_plain = source_plain(source_epub, chapter_rel)
    if in_paras == src_paras and boundaries_follow_source(translated_html, src_plain):
        return {**base, "ok": True, "status": "already_aligned", "output": translated_html}

    # Оригинал для промпта — только тело главы с <p>, без <?xml…>, <head> и DOCTYPE:
    # они жгут токены, не неся структуры абзацев.
    m = re.search(r'<div id="chapter".*?</div>\s*</body>', src_html, re.S)
    src_body = m.group(0) if m else src_html
    values = {
        "{source}": src_body,
        "{text}": translated_html,
        "{source_paras}": str(src_paras),
        "{input_paras}": str(in_paras),
    }
    prompt = re.sub(
        r"\{(?:source|text|source_paras|input_paras)\}",
        lambda m: values[m.group(0)],
        prompt_template,
    )
    # --verbose: печатать готовый промпт и ответ модели (для разбора провалов).
    if verbose:
        print("=" * 30 + f" REALIGN PROMPT {chapter_rel} " + "=" * 30)
        print(prompt)

    budget = min(32000, max(16000, len(translated_html)))
    reply, last = None, None
    for _ in range(3):
        try:
            reply = rv.call_model(endpoint, headers, model_id, prompt, budget,
                                  timeout, anthropic=anthropic)
            break
        except rv.SilentModelError as exc:
            return {**base, "ok": False, "status": "silent_model", "error": str(exc)}
        except rv.EmptyContentError as exc:
            last = exc
        except Exception as exc:  # noqa: BLE001 — сеть/лимиты: наружу статусом
            return {**base, "ok": False, "status": "api_error", "error": str(exc)}
    if reply is None:
        return {**base, "ok": False, "status": "api_error",
                "error": f"3 попытки: {last}"}

    if verbose:
        print("=" * 30 + f" REALIGN REPLY {chapter_rel} " + "=" * 30)
        print(reply[:4000])
    out = rv.extract_html(reply)
    out_paras = rv.count_paragraphs(out)
    if not out or out_paras == 0:
        return {**base, "ok": False, "status": "empty_reply", "reply_head": reply[:200]}
    if not same_text(translated_html, out):
        return {**base, "ok": False, "status": "text_changed", "output_paragraphs": out_paras}
    if out_paras > src_paras:
        fixed = merge_fragments(out, src_paras)
        fixed_paras = rv.count_paragraphs(fixed)
        if fixed_paras == src_paras and same_text(translated_html, fixed):
            if not boundaries_follow_source(fixed, src_plain):
                return {**base, "ok": False, "status": "boundaries_off",
                        "output_paragraphs": fixed_paras}
            return {**base, "ok": True, "status": "realigned_after_merge",
                    "output_paragraphs": src_paras, "output": fixed}
        return {**base, "ok": False, "status": "paragraph_mismatch",
                "output_paragraphs": out_paras}
    if out_paras != src_paras:
        return {**base, "ok": False, "status": "paragraph_mismatch",
                "output_paragraphs": out_paras}
    if not boundaries_follow_source(out, src_plain):
        return {**base, "ok": False, "status": "boundaries_off",
                "output_paragraphs": out_paras}
    return {**base, "ok": True, "status": "realigned",
            "output_paragraphs": out_paras, "output": out}
