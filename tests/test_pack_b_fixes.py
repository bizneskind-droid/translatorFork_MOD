from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gemini_translator import cli, realign, regrid, review


def _write_epub(path: str, chapters: list[tuple[str, str]]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for rel, content in chapters:
            zf.writestr(rel, content)


class CliPackBFixesTests(unittest.TestCase):
    def test_cleanup_chapter_artifacts_preserves_other_chapters_and_backups(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            epub_dir = os.path.join(tmpdir, "EPUB")
            backups_dir = os.path.join(tmpdir, "prereview_backups")
            os.makedirs(epub_dir)
            os.makedirs(backups_dir)

            ch195 = os.path.join(epub_dir, "chapter_00195_translated_agy.html")
            ch196 = os.path.join(epub_dir, "chapter_00196_translated_agy.html")
            ch196_extra = os.path.join(epub_dir, "chapter_00196_translated_ar.html")
            backup195 = os.path.join(backups_dir, "chapter_00195_translated_agy.html.orig")
            glossary_file = os.path.join(tmpdir, "project_glossary.json")

            for p, txt in (
                (ch195, "<p>195</p>"),
                (ch196, "<p>196</p>"),
                (ch196_extra, "<p>196 extra</p>"),
                (backup195, "<p>195 backup</p>"),
                (glossary_file, "[]"),
            ):
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(txt)

            map_path = os.path.join(tmpdir, "translation_map.json")
            with open(map_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "EPUB/chapter_00195.xhtml": {
                            "_translated_agy.html": "EPUB/chapter_00195_translated_agy.html"
                        },
                        "EPUB/chapter_00196.xhtml": {
                            "_translated_agy.html": "EPUB/chapter_00196_translated_agy.html"
                        },
                    },
                    fh,
                )

            cli._cleanup_chapter_artifacts(tmpdir, "chapter_00196")

            self.assertTrue(os.path.isfile(ch195))
            self.assertTrue(os.path.isfile(backup195))
            self.assertTrue(os.path.isfile(glossary_file))
            self.assertFalse(os.path.exists(ch196))
            self.assertFalse(os.path.exists(ch196_extra))
            with open(map_path, "r", encoding="utf-8") as fh:
                tmap = json.load(fh)
            self.assertIn("EPUB/chapter_00195.xhtml", tmap)
            self.assertNotIn("EPUB/chapter_00196.xhtml", tmap)

    def test_command_pipeline_fallback_does_not_wipe_project_and_parses_harvest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            epub_path = os.path.join(tmpdir, "book.epub")
            _write_epub(epub_path, [("EPUB/chapter_00196.xhtml", "<html><body><p>Hi</p></body></html>")])

            project_dir = os.path.join(tmpdir, "project")
            os.makedirs(os.path.join(project_dir, "EPUB"))
            os.makedirs(os.path.join(project_dir, "prereview_backups"))
            ch195 = os.path.join(project_dir, "EPUB", "chapter_00195_translated_agy.html")
            backup195 = os.path.join(project_dir, "prereview_backups", "chapter_00195_translated_agy.html.orig")
            with open(ch195, "w", encoding="utf-8") as fh:
                fh.write("<p>keep 195</p>")
            with open(backup195, "w", encoding="utf-8") as fh:
                fh.write("<p>keep backup</p>")
            with open(os.path.join(project_dir, "translation_map.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "EPUB/chapter_00195.xhtml": {"_translated_agy.html": "EPUB/chapter_00195_translated_agy.html"},
                        "EPUB/chapter_00196.xhtml": {"_translated_agy.html": "EPUB/chapter_00196_translated_agy.html"},
                    },
                    fh,
                )
            with open(os.path.join(project_dir, "EPUB", "chapter_00196_translated_agy.html"), "w", encoding="utf-8") as fh:
                fh.write("")  # empty broken file from prior failed attempt

            glossary_path = os.path.join(tmpdir, "glossary.json")
            with open(glossary_path, "w", encoding="utf-8") as fh:
                json.dump([], fh)

            # Remove chapter 196 file first so command_pipeline enters translation branch,
            # while leaving a stale translation_map entry for 196.
            os.remove(os.path.join(project_dir, "EPUB", "chapter_00196_translated_agy.html"))

            calls = []

            class _FakeProc:
                def __init__(self, cmd):
                    subcmd = cmd[3] if len(cmd) > 3 else ""
                    if subcmd == "translate":
                        prov = cmd[cmd.index("--provider") + 1]
                        if prov == "agy":
                            self.stdout = iter(["ERROR contentfiltererror\n"])
                            self.returncode = 1
                        else:
                            out_p = os.path.join(project_dir, "EPUB", "chapter_00196_translated_ar.html")
                            with open(out_p, "w", encoding="utf-8") as fh:
                                fh.write("<p>Перевод 196</p>")
                            self.stdout = iter(["completed\n"])
                            self.returncode = 0
                    elif subcmd == "harvest-terms":
                        payload = {
                            "ok": True,
                            "terms": [{"original": "Soul", "rus": "Душа", "note": "n"}],
                            "conflicts": [],
                            "export": {
                                "added": 1,
                                "added_count": 1,
                                "added_terms": [{"original": "Soul", "rus": "Душа"}],
                            },
                        }
                        self.stdout = iter([json.dumps(payload, ensure_ascii=False) + "\n"])
                        self.returncode = 0
                    elif subcmd in ("review", "realign"):
                        # Stop right after harvest-terms parsing by returning a clean review failure
                        # or review success without touching real APIs.
                        if "--prompt-file" in cmd and "review" in cmd[cmd.index("--prompt-file") + 1]:
                            self.stdout = iter([json.dumps({"ok": True, "results": [{"status": "unchanged"}]}) + "\n"])
                            self.returncode = 0
                        else:
                            self.stdout = iter([json.dumps({"ok": True, "results": [{"status": "unchanged"}]}) + "\n"])
                            self.returncode = 0
                    else:
                        self.stdout = iter(["ok\n"])
                        self.returncode = 0

                def wait(self):
                    return self.returncode

            def fake_popen(cmd, **kwargs):
                calls.append(cmd)
                return _FakeProc(cmd)

            args = SimpleNamespace(
                epub=epub_path,
                project=project_dir,
                chapter=["196"],
                provider="agy",
                model="Gemini 3.8 Flash (High)",
                retry_model="None",
                fallback_provider="agentrouter",
                fallback_model="DeepSeek V4 Flash (AR)",
                fallback_chain=None,
                review_provider=None,
                review_model=None,
                glossary=glossary_path,
                prompt_file="config/hundred_reigns_prompt.txt",
                review_prompt_file="config/hundred_reigns_review_prompt.txt",
                polish_prompt_file="config/hundred_reigns_polish_prompt.txt",
                realign_prompt_file="config/hundred_reigns_realign_prompt.txt",
                timeout=60,
                retries=1,
                skip_polish=True,
                skip_insert=True,
            )

            buf = io.StringIO()
            with patch("subprocess.Popen", side_effect=fake_popen), redirect_stdout(buf):
                # review stage copies src_html into stages_dir and checks rev_out; mock stages or skip via polish
                # Let's simulate review writing rev_out via fake_popen:
                try:
                    cli.command_pipeline(args)
                except cli.CliError:
                    # Review stage doesn't write rev_out in our minimal stub — that's after fallback & harvest!
                    pass

            out_text = buf.getvalue()
            self.assertTrue(os.path.isfile(ch195))
            self.assertTrue(os.path.isfile(backup195))
            self.assertIn("Предложено терминов: 1, добавлено в глоссарий: 1", out_text)
            self.assertIn("* Soul -> Душа (n) [ДОБАВЛЕН]", out_text)
            self.assertNotIn("Ошибка вывода отчёта", out_text)

    def test_chapter_number_and_count_terms_ahead_strip_suffix_and_html(self):
        self.assertEqual(cli._chapter_number("EPUB/chapter_00196_translated_ds4.html"), 196)
        self.assertEqual(cli._chapter_number("EPUB/chapter_00196_translated_g61gl_reviewed.html"), 196)
        self.assertEqual(cli._chapter_number("EPUB/chapter_00012_realigned.xhtml"), 12)

        with tempfile.TemporaryDirectory() as tmpdir:
            epub_path = os.path.join(tmpdir, "book.epub")
            _write_epub(
                epub_path,
                [
                    ("EPUB/chapter_00005.xhtml", "<html><body><p>ArcaneCore</p></body></html>"),
                    ("EPUB/chapter_00196.xhtml", "<html><body><p>ArcaneCore</p></body></html>"),
                    (
                        "EPUB/chapter_00197.xhtml",
                        "<html><head><title>title</title><style>.System{color:red}</style></head>"
                        "<body><div class='head'><p><em>Arcane</em>Core &amp; Void&#39;s</p>"
                        "<p class='System'>Plain text without those words.</p></div></body></html>",
                    ),
                    (
                        "EPUB/chapter_00198.xhtml",
                        "<html><body><p>ArcaneCore returns here.</p></body></html>",
                    ),
                ],
            )
            stats = cli._count_terms_ahead(
                epub_path,
                ["ArcaneCore", "System", "head", "Void's"],
                ["EPUB/chapter_00196_translated_ds4.html"],
            )
            # Only chapters 197 and 198 should be scanned (NOT chapters 5..196).
            self.assertEqual(stats["ArcaneCore"]["scanned_chapters"], 2)
            self.assertEqual(stats["ArcaneCore"]["count"], 2)
            self.assertEqual(stats["ArcaneCore"]["chapters"], ["chapter_00197.xhtml", "chapter_00198.xhtml"])
            # Tag names / CSS classes / <style> must not be counted.
            self.assertEqual(stats["System"]["count"], 0)
            self.assertEqual(stats["head"]["count"], 0)
            # Entities unescaped before counting.
            self.assertEqual(stats["Void's"]["count"], 1)

    def test_harvest_terms_keeps_tags_on_error_and_filters_terms_by_min_ahead(self):
        parser = cli.build_parser()
        with tempfile.TemporaryDirectory() as tmpdir:
            project_dir = os.path.join(tmpdir, "project")
            os.makedirs(os.path.join(project_dir, "EPUB"))
            html_file = os.path.join(project_dir, "EPUB", "chapter_00001_translated_ds4.html")
            original_content = (
                "<html><body><p>Текст</p></body></html>\n"
                '<!--NEW_TERMS [{"original": "KeepTerm", "rus": "Оставить", "note": ""}, '
                '{"original": "DropTerm", "rus": "Отбросить", "note": ""}]-->\n'
            )
            with open(html_file, "w", encoding="utf-8") as fh:
                fh.write(original_content)

            epub_path = os.path.join(tmpdir, "book.epub")
            _write_epub(
                epub_path,
                [
                    ("EPUB/chapter_00001.xhtml", "<html><body><p>KeepTerm DropTerm</p></body></html>"),
                    ("EPUB/chapter_00002.xhtml", "<html><body><p>KeepTerm</p></body></html>"),
                    ("EPUB/chapter_00003.xhtml", "<html><body><p>KeepTerm</p></body></html>"),
                ],
            )

            # 1) Missing --export-to file must fail BEFORE stripping NEW_TERMS from HTML.
            missing_glossary = os.path.join(tmpdir, "missing.json")
            args_missing = parser.parse_args(
                ["harvest-terms", "--epub", epub_path, "--project", project_dir, "--export-to", missing_glossary]
            )
            with self.assertRaises(cli.CliError):
                args_missing.func(args_missing)
            with open(html_file, "r", encoding="utf-8") as fh:
                self.assertIn("<!--NEW_TERMS", fh.read())

            # 2) Missing --epub must fail BEFORE stripping NEW_TERMS from HTML.
            args_bad_epub = parser.parse_args(
                ["harvest-terms", "--epub", os.path.join(tmpdir, "nope.epub"), "--project", project_dir]
            )
            with self.assertRaises(cli.CliError):
                args_bad_epub.func(args_bad_epub)
            with open(html_file, "r", encoding="utf-8") as fh:
                self.assertIn("<!--NEW_TERMS", fh.read())

            # 3) Error during _merge_into_authoritative must leave NEW_TERMS intact.
            glossary_path = os.path.join(tmpdir, "glossary.json")
            with open(glossary_path, "w", encoding="utf-8") as fh:
                json.dump([], fh)
            args_merge_err = parser.parse_args(
                ["harvest-terms", "--epub", epub_path, "--project", project_dir,
                 "--export-to", glossary_path, "--min-ahead", "2"]
            )
            with patch("gemini_translator.cli._merge_into_authoritative", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    args_merge_err.func(args_merge_err)
            with open(html_file, "r", encoding="utf-8") as fh:
                self.assertIn("<!--NEW_TERMS", fh.read())

            # 4) Successful run with --min-ahead 2 returns only accepted in "terms",
            # rejected in "rejected_terms", and added_count in "export", then strips tags.
            res = args_merge_err.func(args_merge_err)
            self.assertTrue(res["ok"])
            self.assertEqual([t["original"] for t in res["terms"]], ["KeepTerm"])
            self.assertEqual([t["original"] for t in res["rejected_terms"]], ["DropTerm"])
            self.assertEqual(res["accepted"], 1)
            self.assertEqual(res["export"]["added"], 1)
            self.assertEqual(res["export"]["added_count"], 1)
            self.assertEqual(len(res["export"]["added_terms"]), 1)
            with open(html_file, "r", encoding="utf-8") as fh:
                self.assertNotIn("NEW_TERMS", fh.read())


class RegridPackBFixesTests(unittest.TestCase):
    def test_apply_ops_chained_merges_three_paragraphs(self):
        html = "<html><body><p>Первый.</p>\n<p>Второй.</p>\n<p>Третий.</p>\n<p>Четвёртый.</p></body></html>"
        out = regrid._apply_ops(html, {}, {0, 1})
        self.assertEqual(regrid.count_p(out), 2)
        self.assertEqual(regrid._plain(out), "Первый. Второй. Третий. Четвёртый.")

        # End-to-end: 1 source paragraph split into 3 in model output
        src = "<html><body><p>Первый. Второй. Третий.</p><p>Четвёртый.</p></body></html>"
        split3 = "<html><body><p>Первый.</p><p>Второй.</p><p>Третий.</p><p>Четвёртый.</p></body></html>"
        res = regrid.regrid_to_input(split3, src)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["result_paragraphs"], 2)
        self.assertEqual(regrid._plain(res["html"]), regrid._plain(split3))

    def test_regrid_deduplicates_splits_before_computing_have(self):
        # Two short input sentences inside p0 snap to the same sentence end in out[0],
        # while out[1] is long enough (> _MIN_SPLIT_CHARS) for step 3 fallback split.
        in_html = (
            "<html><body>"
            "<p>Раз два три.</p>"
            "<p>Четыре пять.</p>"
            "<p>Шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать.</p>"
            f"<p>{'Длинный текст. ' * 20}</p>"
            "<p>Хвост абзаца второй части.</p>"
            "</body></html>"
        )
        out_html = (
            "<html><body>"
            "<p>Раз два три. Четыре пять. Шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать.</p>"
            f"<p>{'Длинный текст. ' * 20} Хвост абзаца второй части.</p>"
            "</body></html>"
        )
        res = regrid.regrid_to_input(out_html, in_html)
        # First paragraph had two boundaries; if they snap to distinct or same cut,
        # deduplication ensures step 3 still produces the remaining needed cuts when possible.
        self.assertEqual(len(set(int(c) for cs in res["splits"].values() for c in cs)), sum(len(cs) for cs in res["splits"].values()))
        # Specifically verify duplicate cuts in splits[0] trigger step 3 when two boundaries collide
        long_mid = "Слово " * 45 + "Конец."
        in_collide = (
            "<html><body>"
            "<p>Начало.</p>"
            "<p>Крошка.</p>"
            "<p>Середина.</p>"
            f"<p>{long_mid}</p>"
            "<p>Финал.</p>"
            "</body></html>"
        )
        out_collide = (
            "<html><body>"
            "<p>Начало. Крошка Середина.</p>"
            f"<p>{long_mid} Финал.</p>"
            "</body></html>"
        )
        res2 = regrid.regrid_to_input(out_collide, in_collide)
        for cs in res2["splits"].values():
            self.assertEqual(len(cs), len(set(cs)))

    def test_split_paragraph_balances_inline_tags_and_rejects_broken_tags(self):
        par = '<p class="thought"><em><strong>Первое предложение.</strong> Второе предложение.</em></p>'
        cut = len("Первое предложение. ")
        # Cut inside outer <em>...</em> after <strong>...</strong>
        pieces = regrid._split_paragraph(par, [cut - 1])
        self.assertEqual(len(pieces), 2)
        for piece in pieces:
            ET.fromstring(piece)  # valid XML!
        self.assertEqual(
            regrid._plain("".join(pieces)),
            "Первое предложение. Второе предложение.",
        )

        nested = '<p><span class="q"><em>Первая фраза. Вторая фраза.</em></span></p>'
        pieces_nested = regrid._split_paragraph(nested, [len("Первая фраза.")])
        self.assertEqual(len(pieces_nested), 2)
        for piece in pieces_nested:
            ET.fromstring(piece)
        self.assertIn("<em>", pieces_nested[0])
        self.assertIn("</em>", pieces_nested[0])
        self.assertIn('<span class="q"><em>', pieces_nested[1])

        # Malformed unbalanced inline tags must not produce broken split pieces
        broken = "<p><em>Первая фраза. Вторая фраза.</p>"
        self.assertEqual(regrid._split_paragraph(broken, [len("Первая фраза.")]), [broken])

    def test_p_patterns_word_boundary_case_insensitive_and_html_unescape(self):
        sample = "<pre>код</pre><picture><img/></picture><P>Первый.</P><p class='x'>Второй.</p>"
        self.assertEqual(regrid.count_p(sample), 2)
        self.assertEqual(len(regrid._spans(sample)), 2)
        self.assertIsNotNone(regrid._parts("<P>Тест.</P>"))

        ent_html = "<p>Alpha &amp; Beta &mdash; Gamma&nbsp;Delta.</p>"
        self.assertEqual(regrid._plain(ent_html), "Alpha & Beta — Gamma Delta.")

        src = "<html><body><p>Alpha &amp; Beta.</p><p>Gamma&nbsp;Delta.</p></body></html>"
        merged = "<html><body><p>Alpha &amp; Beta. Gamma&nbsp;Delta.</p></body></html>"
        res = regrid.regrid_to_input(merged, src)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["result_paragraphs"], 2)


class RealignAndReviewPackBFixesTests(unittest.TestCase):
    def test_norm_text_unescapes_html_entities(self):
        a = "<html><body><p>Привет&nbsp;&mdash;&nbsp;мир &amp; тест!</p></body></html>"
        b = "<html><body><p>Привет\xa0—\xa0мир & тест!</p></body></html>"
        self.assertTrue(realign.same_text(a, b))

    def test_merge_fragments_handles_attributes_and_chained_fragments(self):
        html = (
            '<p class="speech">Длинный первый абзац с нормальным текстом.</p>'
            '<p class="frag">Ок.</p>'
            '<p class="frag">Да.</p>'
        )
        merged = realign.merge_fragments(html, 1)
        self.assertEqual(review.count_paragraphs(merged), 1)
        self.assertTrue(realign.same_text(html, merged))
        self.assertNotIn('class="frag">', merged)
        ET.fromstring(merged)

        # Fragment before and after a middle paragraph -> merged.get(a, paras[a]) preserves both!
        html2 = '<p class="a">Эй.</p><p class="b">Средний абзац.</p><p class="c">Ого.</p>'
        merged2 = realign.merge_fragments(html2, 1)
        self.assertEqual(review.count_paragraphs(merged2), 1)
        self.assertTrue(realign.same_text(html2, merged2))

    def test_realign_chapter_calls_merge_fragments_before_boundaries_check(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            epub_path = os.path.join(tmpdir, "src.epub")
            src_paras = "".join(f"<p>Source paragraph {i} with enough length.</p>" for i in range(6))
            _write_epub(epub_path, [("Text/ch1.xhtml", f"<html><body>{src_paras}</body></html>")])

            # Input has 5 paragraphs (< 6 source paragraphs), so realign runs.
            # Model returns 7 paragraphs (6 normal + 1 short stray fragment).
            model_reply = (
                "".join(f"<p>Перевод абзаца номер {i} достаточной длины.</p>" for i in range(5))
                + "<p>Хвост.</p>"
                + "<p>Ещё абзац достаточной длины.</p>"
            )
            translated_same = (
                "".join(f"<p>Перевод абзаца номер {i} достаточной длины.</p>" for i in range(4))
                + "<p>Перевод абзаца номер 4 достаточной длины. Хвост. Ещё абзац достаточной длины.</p>"
            )
            with patch("gemini_translator.review.call_model", return_value=model_reply):
                res = realign.realign_chapter(
                    source_epub=epub_path,
                    chapter_rel="Text/ch1.xhtml",
                    translated_html=translated_same,
                    prompt_template="{source}\n{text}",
                    endpoint="http://127.0.0.1:1/v1/chat/completions",
                    headers={},
                    model_id="stub",
                )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["status"], "realigned_after_merge")
            self.assertEqual(res["output_paragraphs"], 6)

    def test_single_pass_prompt_replacement_in_realign_and_review(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            epub_path = os.path.join(tmpdir, "src.epub")
            _write_epub(
                epub_path,
                [("Text/ch1.xhtml", "<html><body><p>Source with literal {text} and {rules} token.</p></body></html>")],
            )
            captured = []

            def fake_call(endpoint, headers, model_id, prompt, budget, timeout, anthropic=False):
                captured.append(prompt)
                return "<p>Перевод без изменений.</p>"

            with patch("gemini_translator.review.call_model", side_effect=fake_call):
                realign.realign_chapter(
                    source_epub=epub_path,
                    chapter_rel="Text/ch1.xhtml",
                    translated_html="<p>Перевод без изменений.</p><p>Второй.</p>",
                    prompt_template="SRC={source}\nTXT={text}",
                    endpoint="http://127.0.0.1:1/v1/chat/completions",
                    headers={},
                    model_id="stub",
                )
                review.review_chapter(
                    cn_epub=epub_path,
                    chapter_rel="Text/ch1.xhtml",
                    translated_html="<p>Перевод без изменений.</p>",
                    glossary={},
                    prompt_template="SRC={source}\nRULES={rules}\nTXT={text}",
                    endpoint="http://127.0.0.1:1/v1/chat/completions",
                    headers={},
                    model_id="stub",
                    project_rules="Rule mentions {text}",
                )

            self.assertEqual(len(captured), 2)
            # Inside SRC, literal {text} must NOT be expanded to translated_html!
            realign_src_part = captured[0].split("\nTXT=")[0]
            self.assertIn("literal {text} and {rules} token", realign_src_part)
            self.assertNotIn("Перевод без изменений", realign_src_part)

            review_src_and_rules = captured[1].split("\nTXT=")[0]
            self.assertIn("literal {text} and {rules} token", review_src_and_rules)
            self.assertIn("Rule mentions {text}", review_src_and_rules)
            self.assertNotIn("Перевод без изменений", review_src_and_rules)


if __name__ == "__main__":
    unittest.main()
