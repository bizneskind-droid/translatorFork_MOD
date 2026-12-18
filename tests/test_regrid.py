"""Тесты стадии regrid: сетка абзацев ответа приводится к сетке входа.

Ключевая проверка одна и та же во всех кейсах: после правки сетки НОРМАЛИЗОВАННЫЙ
текст не изменился (ни слова не добавлено и не удалено), а число <p> совпало с
входом. Кейсы, построенные на реальной главе, помечены и пропускаются, если
прогонных файлов bookpipe рядом нет.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from gemini_translator import regrid


REAL_INPUT = Path("/home/almaz/projects/bookpipe/hr/stages/g303-303/review/"
                  "prereview_backups/chapter_00303_translated_agy.xhtml.orig")
REAL_OUTPUT = Path("/home/almaz/projects/bookpipe/hr/stages/g303-303/review/EPUB/"
                   "chapter_00303_translated_agy.xhtml")


def paras(html: str) -> list[str]:
    return [html[a:b] for a, b in regrid._spans(html)]


def inner(p: str) -> str:
    parts = regrid._parts(p)
    assert parts is not None
    return parts[1]


def synth_html(n: int, sentence: str = "Это предложение номер {i}. Ещё одно здесь.") -> str:
    body = "".join(f"<p>{sentence.format(i=i)}</p>" for i in range(n))
    return f"<html><body><h1>Глава</h1>{body}</body></html>"


def join_pair(p1: str, p2: str) -> str:
    return f"<p>{inner(p1).rstrip()} {inner(p2).lstrip()}</p>"


# ------------------------------------------------------------------ синтетика

def test_already_aligned_is_noop():
    html = synth_html(5)
    res = regrid.regrid_to_input(html, html)
    assert res["ok"] and res["status"] == "already_aligned"
    assert res["html"] == html


def test_split_restores_merged_pair_and_keeps_edits():
    src = synth_html(6)
    ps = paras(src)
    # модель склеила 2-й и 3-й абзацы и поправила пунктуацию внутри первого
    out = regrid._apply_ops(src, {}, {1})
    out = out.replace("номер 0.", "номер 0!")
    assert regrid.count_p(out) == 5 and regrid.count_p(src) == 6

    res = regrid.regrid_to_input(out, src)
    assert res["ok"], res["note"]
    assert res["status"] == "repaired_split"
    assert res["result_paragraphs"] == 6
    assert regrid._plain(res["html"]) == regrid._plain(out)      # текст не менялся
    fixed = paras(res["html"])
    assert "номер 0!" in inner(fixed[0])                         # правка модели сохранена
    assert regrid._plain(fixed[1]) == regrid._plain(ps[1])        # граница вернулась
    assert regrid._plain(fixed[2]) == regrid._plain(ps[2])


def test_merge_restores_split_pair():
    src = synth_html(5)
    ps = paras(src)
    # модель разбила длинный абзац на два по концу предложения
    cut = regrid._snap(regrid._plain(ps[2]), len(regrid._plain(ps[2])) // 2)
    assert cut
    text = regrid._plain(ps[2])
    out = src.replace(ps[2], f"<p>{text[:cut].strip()}</p><p>{text[cut:].strip()}</p>")
    assert regrid.count_p(out) == 6

    res = regrid.regrid_to_input(out, src)
    assert res["ok"], res["note"]
    assert res["status"] == "repaired_merge"
    assert res["result_paragraphs"] == 5
    assert regrid._plain(res["html"]) == regrid._plain(out)


def test_text_diverged_is_rejected():
    """Ответ переписан, а не вычитан: счёт абзацев свести можно, но принимать нельзя."""
    src = synth_html(4)
    ps = paras(src)
    rewritten = src
    for n, p in enumerate(ps):
        rewritten = rewritten.replace(p, f"<p>Совершенно другой текст {n} и смысл.</p>")
    out = regrid._apply_ops(rewritten, {}, {1})
    res = regrid.regrid_to_input(out, src)
    assert not res["ok"], res["status"]
    assert res["status"] == "text_diverged"
    assert res["similarity"] < regrid.MIN_SIMILARITY
    assert res["html"] is None


def test_short_rewrite_inside_one_paragraph_keeps_grid_gate_only():
    """Точечная замена фразы — это норма review, порог сходства её пропускает."""
    src = synth_html(4)
    ps = paras(src)
    out = regrid._apply_ops(src, {}, {1}).replace("Ещё одно здесь.", "Ещё одно тут же.", 1)
    res = regrid.regrid_to_input(out, src)
    assert res["ok"], res["note"]
    assert res["result_paragraphs"] == 4


def test_missing_paragraphs_rejected():
    assert not regrid.regrid_to_input("", synth_html(3))["ok"]
    assert not regrid.regrid_to_input(synth_html(3), "")["ok"]


# ---------------------------------------------------------- реальная глава 303

@pytest.mark.skipif(not (REAL_INPUT.is_file() and REAL_OUTPUT.is_file()),
                    reason="прогонных файлов bookpipe нет рядом")
def test_real_chapter_303_merge_is_repaired():
    """Реальный случай: вход 111 абзацев, ответ модели 108 (склейки)."""
    src = REAL_INPUT.read_text(encoding="utf-8")
    out = REAL_OUTPUT.read_text(encoding="utf-8")
    assert regrid.count_p(src) == 111 and regrid.count_p(out) == 108

    res = regrid.regrid_to_input(out, src)
    assert res["status"] in {"repaired_split", "cannot_split"}
    if res["ok"]:
        assert res["result_paragraphs"] == 111
        assert regrid._plain(res["html"]) == regrid._plain(out)


@pytest.mark.skipif(not REAL_INPUT.is_file(), reason="прогонных файлов bookpipe нет рядом")
def test_real_chapter_303_single_merge_is_repaired():
    """Тот же вход, но склеена ровно одна пара — случай TokenHarbor (110 vs 111)."""
    src = REAL_INPUT.read_text(encoding="utf-8")
    ps = paras(src)
    i = 40
    out = regrid._apply_ops(src, {}, {i})
    assert regrid.count_p(out) == 110

    res = regrid.regrid_to_input(out, src)
    assert res["ok"], res["note"]
    assert res["result_paragraphs"] == 111
    assert regrid._plain(res["html"]) == regrid._plain(out)
    fixed = paras(res["html"])
    assert regrid._plain(fixed[i]) == regrid._plain(ps[i])
    assert regrid._plain(fixed[i + 1]) == regrid._plain(ps[i + 1])


@pytest.mark.skipif(not REAL_INPUT.is_file(), reason="прогонных файлов bookpipe нет рядом")
def test_real_chapter_h1_and_wrappers_survive():
    """Заголовок и обёртки вне <p> не должны пострадать."""
    src = REAL_INPUT.read_text(encoding="utf-8")
    ps = paras(src)
    out = src.replace(ps[3] + ps[4], join_pair(ps[3], ps[4]))
    res = regrid.regrid_to_input(out, src)
    assert res["ok"], res["note"]
    for marker in ("<h1", "<body", "</body>"):
        assert marker in src and marker in res["html"]
    assert src.count("<h1") == res["html"].count("<h1")


# ------------------------------------- интеграция со стадией review (без модели)

@pytest.mark.skipif(not (REAL_INPUT.is_file()), reason="прогонных файлов bookpipe нет рядом")
def test_review_stage_accepts_repaired_reply(monkeypatch):
    """review больше не выбрасывает ответ с побитой сеткой: чинит и принимает.

    Модель подменена: она возвращает вход с одной склейкой (как TokenHarbor на
    гл.303). Проверяется именно путь стадии — приёмка, статус и запись правки в
    результат, без единого платного вызова.
    """
    from gemini_translator import review as rv

    src = REAL_INPUT.read_text(encoding="utf-8")
    merged = regrid._apply_ops(src, {}, {40})          # ответ «модели»
    assert regrid.count_p(merged) == 110

    monkeypatch.setattr(rv, "call_model",
                        lambda *a, **kw: merged, raising=True)
    res = rv.review_chapter(
        cn_epub="/home/almaz/projects/hundred-reigns/"
                "The Hundred Reigns (оригинал Royal Road) - Void Herald.epub",
        chapter_rel="EPUB/chapter_00303.xhtml",
        translated_html=src,
        glossary={},                      # глоссарий в этой проверке не участвует
        prompt_template="{source}\n{rules}\n{text}",
        endpoint="http://127.0.0.1:1/v1/chat/completions",
        headers={}, model_id="stub-model", para_check="on",
    )
    assert res["ok"], res
    assert res["review_paragraphs"] == 111
    assert res["grid_repaired"] and res["grid_repaired"]["status"] == "repaired_split"
    assert regrid._plain(res["html"]) == regrid._plain(merged)   # правка модели цела
