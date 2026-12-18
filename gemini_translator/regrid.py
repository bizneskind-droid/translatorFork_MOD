"""Regrid stage: вернуть абзацную сетку ответа модели к сетке её входа.

Зачем
-----
Стадии `review`/`polish` сверяют число `<p>` ответа с числом `<p>` входа (и с
числом абзацев оригинала). Расхождение сегодня означает отказ: ответ модели
выбрасывается ЦЕЛИКОМ, стадия уходит на следующего провайдера. Между тем обычно
модель не теряет текст, а сдвигает границу — склеивает пару абзацев или,
наоборот, разбивает один. Сдвиг лечится без модели: у нас есть ТОТ ЖЕ текст до её
правки (вход стадии), поэтому границы восстанавливаются по нему.

Что делает
----------
`regrid_to_input(output_html, input_html)` выравнивает текст ответа по тексту
входа (посимвольный diff), переносит границы абзацев входа в координаты ответа и
приводит сетку ответа к ним:
  * меньше абзацев, чем на входе → абзац, внутри которого оказалась граница
    входа, разрезается по концу предложения рядом с этой границей;
  * больше абзацев → склеиваются пары, чья общая граница не соответствует
    никакой границе входа.

Инвариант приёмки (кто валидирует)
----------------------------------
Текст не меняется: сравнивается нормализованный текст (без тегов и пробелов) до
и после. Меняются только границы `<p>`. Плюс число абзацев должно ровно
совпасть с входом. Не сошлось что-то одно — результат не принимается, и
вызывающий оставляет прежнее поведение (отказ стадии, переход к следующему
провайдеру). Ни одного слова не добавляется и не удаляется: переносится только
граница.

Границы применимости
--------------------
Способ работает, пока ответ похож на вход: review/polish правят пунктуацию и
формулировки, но не переписывают главу. Если модель разбила абзац посреди фразы
и рядом нет конца предложения, разрез не делается — статус `cannot_split`.
"""

from __future__ import annotations

import difflib
import html
import re

P_SPAN = re.compile(r"<p\b[^>]*>(?:(?!</p>).)*?</p>|<p\b[^>]*/>", re.S | re.I)
_P_PARTS = re.compile(r"^(\s*<p\b[^>]*>)(.*?)(</p\s*>\s*)$", re.S | re.I)
_TAG = re.compile(r"<[^>]+>", re.S)
_TAG_OR_COMMENT = re.compile(r"<!--.*?-->|<[^>]+>", re.S)
_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]+);")
_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img",
    "input", "link", "meta", "param", "source", "track", "wbr",
})

#: Расхождение позиций в пределах стольких знаков — это та же граница, чуть
#: поехавшая из-за правки пунктуации рядом с ней.
EDGE_TOLERANCE = 24
#: Насколько далеко от предсказанной границы разрешено искать конец предложения.
SENTENCE_WINDOW = 240
#: Знаки, после которых разрез безопасен: дальше начинается новый абзац.
_SENT_END = ".!?…»\"')"
#: Абзац короче — не кандидат на разрез «по длине».
_MIN_SPLIT_CHARS = 220
#: Минимальное сходство ответа со входом: ниже — это не вычитка, а пересказ.
MIN_SIMILARITY = 0.90


def count_p(html_text: str) -> int:
    return len(re.findall(r"<p\b[^>]*>", html_text, re.I))


def _plain(html_text: str) -> str:
    """Текст без тегов, пробелы схлопнуты — база и для сравнения, и для diff.

    Граница абзаца (`</p>`) считается пробелом: абзацы — это соседние куски
    прозы, и разрез/склейка границы не должны выглядеть как потерянный пробел.
    """
    spaced = re.sub(r"</p\s*>", " ", html_text, flags=re.I)
    unescaped = html.unescape(_TAG.sub("", spaced))
    return re.sub(r"\s+", " ", unescaped).strip()


def _spans(html_text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in P_SPAN.finditer(html_text)]


def _parts(paragraph_html: str) -> tuple[str, str, str] | None:
    m = _P_PARTS.match(paragraph_html)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3)


def _plain_map(inner_html: str) -> tuple[str, list[int]]:
    """Схлопнутый текст `inner_html` и карта: индекс текста -> индекс в HTML.

    Теги выбрасываются, пробельные серии схлопываются в один пробел, края
    обрезаются. Для пробела карта указывает на начало пробельной серии, поэтому
    разрез по индексу текста попадает в осмысленную позицию HTML.
    """
    chars: list[str] = []
    idx: list[int] = []
    i, n = 0, len(inner_html)
    run_start = None
    while i < n:
        c = inner_html[i]
        if c == "<":
            j = inner_html.find(">", i)
            i = n if j == -1 else j + 1
            continue
        if c == "&":
            ent_m = _ENTITY_RE.match(inner_html, i)
            if ent_m:
                decoded = html.unescape(ent_m.group(0))
                if decoded != ent_m.group(0):
                    for ch in decoded:
                        if ch.isspace():
                            if run_start is None and chars and chars[-1] != " ":
                                run_start = i
                        else:
                            if run_start is not None:
                                chars.append(" ")
                                idx.append(run_start)
                                run_start = None
                            chars.append(ch)
                            idx.append(i)
                    i = ent_m.end()
                    continue
        if c.isspace():
            if run_start is None and chars and chars[-1] != " ":
                run_start = i
            i += 1
            continue
        if run_start is not None:
            chars.append(" ")
            idx.append(run_start)
            run_start = None
        chars.append(c)
        idx.append(i)
        i += 1
    return "".join(chars), idx


def _flat(texts: list[str]) -> tuple[str, list[int]]:
    """Склейка абзацев через пробел + стартовые позиции каждого абзаца."""
    starts: list[int] = []
    pos = 0
    for t in texts:
        starts.append(pos)
        pos += len(t) + 1
    return " ".join(texts), starts


def _pos_map(opcodes: list[tuple], dst_len: int):
    """Монотонная карта: индекс в источнике -> индекс в цели (по опкодам diff)."""
    def f(i: int) -> int:
        prev_j = 0
        for tag, i1, i2, j1, j2 in opcodes:
            if i < i1:
                return prev_j
            if i1 <= i <= i2:
                if tag == "equal":
                    return min(j1 + (i - i1), dst_len)
                li, lj = i2 - i1, j2 - j1
                if li <= 0:
                    return j1
                return min(j1 + int(round((i - i1) * lj / li)), dst_len)
            prev_j = j2
        return dst_len
    return f


def _locate(offset: int, starts: list[int], texts: list[str]) -> tuple[int, int]:
    """Координата в склейке -> (индекс абзаца, смещение внутри его текста)."""
    p = 0
    for k, st in enumerate(starts):
        if offset >= st:
            p = k
        else:
            break
    return p, max(0, offset - starts[p])


def _snap(text: str, pos: int, window: int = SENTENCE_WINDOW) -> int | None:
    """Сдвинуть позицию разреза к концу предложения рядом (ближайший приоритет)."""
    if pos <= 0 or pos >= len(text):
        return None
    for d in range(window + 1):
        for cand in (pos + d, pos - d):
            if cand <= 0 or cand >= len(text):
                continue
            if text[cand - 1] in _SENT_END and (cand == len(text) - 1 or text[cand] == " "):
                return cand
    return None


def _at_edge(off: int, text_len: int, edge: int) -> bool:
    """Стоит ли предсказанная граница на краю абзаца (т.е. граница уже есть).

    Допуск ОТНОСИТЕЛЬНЫЙ: в коротком абзаце (53 знака) абсолютные 24 накрывают
    весь текст, и настоящая склейка двух коротких абзацев выглядит как «граница
    на месте».
    """
    tol = min(edge, max(4, text_len // 5))
    return off <= tol or off >= text_len - tol


def _advance_tag_stack(slice_html: str, stack: list[tuple[str, str]]) -> list[tuple[str, str]] | None:
    """Отследить стек незакрытых inline-тегов на фрагменте HTML; None при дисбалансе."""
    cur = list(stack)
    for m in _TAG_OR_COMMENT.finditer(slice_html):
        tok = m.group(0)
        if tok.startswith(("<!--", "<!", "<?")) or tok.endswith("/>"):
            continue
        if tok.startswith("</"):
            name_m = re.match(r"</\s*([A-Za-z0-9:_-]+)", tok)
            if not name_m:
                return None
            name = name_m.group(1).lower()
            if not cur or cur[-1][0] != name:
                return None
            cur.pop()
        else:
            name_m = re.match(r"<\s*([A-Za-z0-9:_-]+)", tok)
            if not name_m:
                return None
            name = name_m.group(1).lower()
            if name not in _VOID_TAGS:
                cur.append((name, tok))
    return cur


def _split_paragraph(par_html: str, cuts: list[int]) -> list[str]:
    """Разрезать абзац по позициям в его ТЕКСТЕ (не в HTML)."""
    parts = _parts(par_html)
    if parts is None:
        return [par_html]
    open_tag, body, close_tag = parts
    text, idx = _plain_map(body)
    if text != _plain(par_html):            # разошлись карты — не режем наугад
        return [par_html]
    cs = sorted({c for c in cuts if 0 < c < len(text)})
    if not cs:
        return [par_html]
    pieces: list[str] = []
    prev_html = 0
    stack: list[tuple[str, str]] = []
    for c in cs + [len(text)]:
        html_pos = idx[c] if c < len(text) else len(body)
        chunk = body[prev_html:html_pos].strip()
        if chunk:
            prefix_tags = list(stack)
            next_stack = _advance_tag_stack(chunk, stack)
            if next_stack is None:
                return [par_html]
            while prefix_tags:
                close_m = re.match(
                    rf"^</\s*{re.escape(prefix_tags[-1][0])}\s*>\s*",
                    chunk,
                    re.I,
                )
                if not close_m:
                    break
                prefix_tags.pop()
                chunk = chunk[close_m.end():].lstrip()
            reopen = "".join(tok for _, tok in prefix_tags)
            close_open = "".join(f"</{name}>" for name, _ in reversed(next_stack))
            opener = open_tag if not pieces else "<p>"
            closer = close_tag if not pieces else "</p>"
            pieces.append(f"{opener}{reopen}{chunk}{close_open}{closer}")
            stack = next_stack
        prev_html = html_pos
    if stack:
        return [par_html]
    return pieces or [par_html]


def _join_two(first: str, second: str) -> str:
    """Склеить два абзаца в один, сохранив обёртку первого."""
    a, b = _parts(first), _parts(second)
    if a is None or b is None:
        return first + second
    return f"{a[0]}{a[1].rstrip()} {b[1].lstrip()}{a[2]}"


def _apply_ops(html_text: str, splits: dict[int, list[int]], merges: set[int]) -> str:
    """Собрать новый HTML: разрезать абзацы из `splits`, склеить пары из `merges`.

    `merges` — индексы абзацев, которые склеиваются со СЛЕДУЮЩИМ.
    """
    spans = _spans(html_text)
    paras = [html_text[a:b] for a, b in spans]
    out: list[str] = []
    pos = 0
    i = 0
    while i < len(paras):
        a, b = spans[i]
        out.append(html_text[pos:a])        # всё, что стоит до абзаца (заголовок, дивы)
        pos = b
        if i in merges and i + 1 < len(paras):
            combined = paras[i]
            j = i
            while j in merges and j + 1 < len(paras):
                j += 1
                combined = _join_two(combined, paras[j])
            pos = spans[j][1]               # разделитель между склеенной цепочкой отбрасываем
            out.append(combined)
            i = j + 1
            continue
        out.append("\n".join(_split_paragraph(paras[i], splits[i])) if i in splits else paras[i])
        i += 1
    out.append(html_text[pos:])
    return "".join(out)


def regrid_to_input(output_html: str, input_html: str, *,
                    edge: int = EDGE_TOLERANCE,
                    window: int = SENTENCE_WINDOW) -> dict:
    """Привести сетку `output_html` к числу абзацев `input_html`.

    Возвращает: `ok`, `status`, `html` (готовый вывод при `ok`),
    `input_paragraphs`, `output_paragraphs`, `result_paragraphs`, `splits`,
    `merges`, `fallback_cuts`, `unmatched_boundaries`, `note`.
    На диск ничего не пишет — решение принимает вызывающий.
    """
    in_paras = [input_html[a:b] for a, b in _spans(input_html)]
    out_paras = [output_html[a:b] for a, b in _spans(output_html)]
    in_texts = [_plain(p) for p in in_paras]
    out_texts = [_plain(p) for p in out_paras]
    base = {"input_paragraphs": len(in_paras), "output_paragraphs": len(out_paras)}
    if len(in_paras) == len(out_paras):
        return {**base, "ok": True, "status": "already_aligned", "html": output_html,
                "result_paragraphs": len(out_paras), "splits": {}, "merges": [],
                "fallback_cuts": [], "unmatched_boundaries": 0,
                "note": "число абзацев уже совпадает"}
    if not in_paras or not out_paras:
        return {**base, "ok": False, "status": "no_paragraphs", "html": None,
                "result_paragraphs": len(out_paras), "splits": {}, "merges": [],
                "fallback_cuts": [], "unmatched_boundaries": 0,
                "note": "в одном из текстов нет абзацев"}

    in_flat, in_starts = _flat(in_texts)
    out_flat, out_starts = _flat(out_texts)
    to_out = _pos_map(difflib.SequenceMatcher(
        None, in_flat, out_flat, autojunk=False).get_opcodes(), len(out_flat))
    to_in = _pos_map(difflib.SequenceMatcher(
        None, out_flat, in_flat, autojunk=False).get_opcodes(), len(in_flat))

    splits: dict[int, list[int]] = {}
    merges: set[int] = set()
    fallback_cuts: list[list] = []
    unmatched = 0
    need = len(in_paras) - len(out_paras)

    # 1) Границы ВХОДА, которых нет в выводе → разрезать абзац вывода.
    if need > 0:
        for pi in range(1, len(in_paras)):
            p, off = _locate(to_out(in_starts[pi]), out_starts, out_texts)
            if _at_edge(off, len(out_texts[p]), edge):
                continue                        # граница на месте
            cut = _snap(out_texts[p], off, window)
            if cut is None:
                unmatched += 1
                continue
            splits.setdefault(p, []).append(cut)

    # 2) Границы ВЫВОДА, которых нет во входе → склеить пару абзацев.
    if need < 0:
        for pi in range(1, len(out_paras)):
            p, off = _locate(to_in(out_starts[pi]), in_starts, in_texts)
            if _at_edge(off, len(in_texts[p]), edge):
                continue                        # граница законная
            merges.add(pi - 1)

    # 3) Не хватило операций — добираем по самому длинному абзацу (грубо, но
    #    текст не меняется, а число абзацев приводится к цели).
    if need > 0:
        for p in list(splits):
            splits[p] = sorted(set(splits[p]))
        have = sum(len(v) for v in splits.values())
        while have < need:
            cands = [(len(out_texts[i]), i) for i in range(len(out_paras))
                     if i not in splits and len(out_texts[i]) > _MIN_SPLIT_CHARS]
            if not cands:
                break
            _, i = max(cands)
            cut = _snap(out_texts[i], len(out_texts[i]) // 2, window)
            if cut is None:
                break
            splits.setdefault(i, []).append(cut)
            fallback_cuts.append([i, cut])
            have += 1
        unmatched += max(0, need - have)
    elif need < 0:
        have = len(merges)
        while have < -need:
            cands = [(len(out_texts[i]), i) for i in range(len(out_paras) - 1)
                     if i not in merges and i + 1 not in merges]
            if not cands:
                break
            _, i = min(cands)
            merges.add(i)
            fallback_cuts.append([i, "merge"])
            have += 1

    html = _apply_ops(output_html, splits, merges)
    result_paras = count_p(html)
    info = {**base, "result_paragraphs": result_paras,
            "splits": {str(k): v for k, v in splits.items()},
            "merges": sorted(merges), "fallback_cuts": fallback_cuts,
            "unmatched_boundaries": unmatched}
    if result_paras != len(in_paras):
        return {**info, "ok": False,
                "status": "cannot_split" if need > 0 else "cannot_merge",
                "html": None,
                "note": f"сетка не сошлась: {result_paras} вместо {len(in_paras)}"}
    # Приёмка 1: правка сетки не имеет права менять текст ОТВЕТА. Сравнение
    # именно с ответом, а не со входом: формулировки правит модель, и это её
    # право; наша правка обязана быть чисто структурной.
    if _plain(output_html) != _plain(html):
        return {**info, "ok": False, "status": "repair_changed_text", "html": None,
                "note": "текст ответа после пересборки сетки изменился — правка отклонена"}
    # Приёмка 2: ответ не должен быть переписан относительно входа. Иначе
    # принятая «по сетке» чужая глава прошла бы молча (по счёту абзацев стадия
    # смысл не проверяет). Порог мягкий: review правит пунктуацию и формулировки.
    similarity = round(difflib.SequenceMatcher(
        None, _plain(input_html), _plain(html), autojunk=False).ratio(), 4)
    info["similarity"] = similarity
    if similarity < MIN_SIMILARITY:
        return {**info, "ok": False, "status": "text_diverged", "html": None,
                "note": f"ответ слишком далёк от входа (сходство {similarity} < {MIN_SIMILARITY})"}
    return {**info, "ok": True,
            "status": "repaired_split" if need > 0 else "repaired_merge",
            "html": html,
            "note": f"сетка выведена к входу: {len(out_paras)} → {result_paras}, "
                    f"сходство текста {similarity}"
                    + (" (часть разрезов — по длине абзаца)" if fallback_cuts else "")}
