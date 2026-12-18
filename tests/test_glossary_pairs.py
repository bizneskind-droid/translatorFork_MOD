"""Paired glossary contract. No network or user book required."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from zipfile import ZipFile

from gemini_translator import cli
from gemini_translator.api.errors import ValidationFailedError
from gemini_translator.core.worker_helpers.prompt_builder import PromptBuilder
from gemini_translator.core.worker_helpers.taskers.glossary_batch_processor import (
    GlossaryBatchProcessor,
    _build_glossary_stream_turns,
)
from gemini_translator.glossary_pairs import ChapterPair, prepare_pairs, read_pairs, translation_prompt


class GlossaryPairs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / 'src.epub'
        self.dst = self.root / 'dst.epub'
        self.out = self.root / 'out.json'
        self.left = {'chapter_01.xhtml': '<p>杜<em>克</em></p><p>山</p>',
                     'chapter_02.xhtml': '<p>石</p>', 'chapter_03.xhtml': '<p>火</p>',
                     'chapter_04.xhtml': '<p>水</p>'}
        self.right = {'volume_001.xhtml': 'Том', 'ru/chap_3.html': 'Огонь',
                      'ru/chap_1.html': '<p>Иван&nbsp;<em>Петров</em></p><p>Гора</p>',
                      'ru/chap_4.html': '水'}
        for path, data in [(self.src, self.left), (self.dst, self.right)]:
            with ZipFile(path, 'w') as archive:
                for name, text in data.items():
                    archive.writestr(name, f'<html><body>{text}</body></html>')
        self.plan = prepare_pairs(self.src, self.left, self.dst, self.right)

    def args(self, *flags):
        return cli.build_parser().parse_args(['glossary', '--epub', str(self.src),
            '--translation-epub', str(self.dst), '--project', str(self.root / 'project'),
            '--mode', 'batch', '--export-to', str(self.out), *flags])

    def test_inline_and_block_boundaries(self):
        pairs = dict(read_pairs(self.src, self.dst, self.plan.members))
        self.assertEqual(self.plan.skipped, [2, 4])
        first = pairs['chapter_01.xhtml']
        self.assertTrue(first.contains('杜克', 'Иван Петров'))
        self.assertFalse(first.contains('杜克山', 'Иван Петров'))
        self.assertFalse(first.contains('杜克', 'Огонь'))
        self.assertEqual(first.translation, 'Иван Петров\nГора')

    def test_canonical_form_matches_inflected_translation(self):
        pair = ChapterPair(9, 'Dragonsea', 'у Драконьего моря')
        self.assertTrue(pair.contains('Dragonsea', 'Драконье море'))
        self.assertFalse(pair.contains('Dragonsea', 'Драконьего моря'))
        self.assertFalse(pair.contains('Dragonsea', 'Красное море'))

    def test_unknown_fantasy_name_not_rejected_by_case_heuristic(self):
        pair = ChapterPair(10, 'Сюэчжи', 'Мастер Сюэчжи вошёл в зал.')
        self.assertTrue(pair.contains('Сюэчжи', 'Сюэчжи'))

    def test_paired_prompt_omits_legacy_mode_instruction(self):
        manager = Mock()
        manager.fetch_and_clean_glossary.return_value = []
        builder = PromptBuilder(translation_prompt(admission=False), Mock(), False)
        prompt, _, _, log, _ = builder.prepare_for_glossary_generation(
            'Chapter text',
            settings={
                'glossary_generation_prompt': translation_prompt(admission=False),
                'send_notes_in_sequence': True,
                'glossary_merge_mode': 'supplement',
                'initial_glossary_list': [],
                'glossary_is_paired': True,
            },
            task_manager=manager,
        )
        self.assertNotIn('INCREMENTAL_SCAN', prompt)
        self.assertNotIn('ADMISSION THRESHOLD', prompt)
        self.assertNotIn('Arthur', prompt)
        self.assertNotIn('<examples>', prompt)
        self.assertIn('Chapter text', prompt)
        self.assertEqual(log.get('used_for_context', 0), 0)

    def test_translation_prompt_can_disable_admission(self):
        prompt = translation_prompt(admission=False)
        self.assertIn('### Задача', prompt)
        self.assertNotIn('ADMISSION THRESHOLD', prompt)
        self.assertNotIn('DEFAULT VERDICT: REJECT', prompt)

    def test_glossary_stream_setup_preserves_prompt_and_splits_chapters(self):
        prompt = (
            'before\n<reference_knowledge_base>\nKNOWN\n</reference_knowledge_base>\n'
            'pre {text} post'
        )
        setup, turns, groups = _build_glossary_stream_turns(
            prompt.replace('{text}', '[[[HERMES_GLOSSARY_DATA_START]]]chapter-one\n\n-----\n\nchapter-two'
                                      '[[[HERMES_GLOSSARY_DATA_END]]]'),
            ['chapter-one', 'chapter-two'], SimpleNamespace(glossary_stream_max_turn_bytes=1000)
        )
        self.assertIn('<reference_knowledge_base>\nKNOWN\n</reference_knowledge_base>', setup)
        self.assertIn('pre  post', setup)
        self.assertIn('before', setup)
        self.assertIn('post', setup)
        self.assertEqual(len(turns), 1)
        self.assertIn('chapter-one', turns[0])
        self.assertIn('chapter-two', turns[0])
        self.assertEqual(groups, [[0, 1]])

    def test_glossary_stream_splits_to_fit_turn_limit(self):
        prompt = ('[[[HERMES_GLOSSARY_DATA_START]]]' + 'a' * 100 + '\n\n-----\n\n'
                  + 'b' * 100 + '[[[HERMES_GLOSSARY_DATA_END]]]')
        setup, turns, groups = _build_glossary_stream_turns(
            prompt, ['a' * 100, 'b' * 100], SimpleNamespace(glossary_stream_max_turn_bytes=320)
        )
        self.assertEqual(len(turns), 2)
        self.assertEqual(groups, [[0], [1]])
        self.assertNotIn('[[[HERMES_GLOSSARY_DATA_START]]]', setup)

    def test_glossary_stream_rejects_oversized_setup_prompt(self):
        prompt = 'x' * 400 + '[[[HERMES_GLOSSARY_DATA_START]]]ch1[[[HERMES_GLOSSARY_DATA_END]]]'
        with self.assertRaisesRegex(ValidationFailedError, 'setup-промпт'):
            _build_glossary_stream_turns(
                prompt, ['ch1'], SimpleNamespace(glossary_stream_max_turn_bytes=300)
            )

    def test_glossary_stream_skips_setup_turn_when_prompt_fits_single_turn(self):
        manager = Mock()
        manager.fetch_and_clean_glossary.return_value = []
        manager.save_glossary_batch.return_value = dict(total=1, new=1, updated=0)
        stream_call = AsyncMock(return_value=[json.dumps({'杜克': {'rus': 'Иван Петров'}}, ensure_ascii=False)])
        handler = SimpleNamespace(
            supports_glossary_stream=True,
            glossary_stream_max_turn_bytes=170 * 1024,
            call_glossary_stream=stream_call,
        )
        worker = SimpleNamespace(
            worker_id='test',
            task_manager=manager,
            _post_event=Mock(),
            prompt_builder=PromptBuilder('', Mock(), False),
            glossary_generation_prompt=translation_prompt(admission=False),
            glossary_translation_epub=self.dst,
            glossary_translation_members=self.plan.members,
            api_handler_instance=handler,
            debug_operation_context=lambda ctx: patch('builtins.id', id),
        )
        processor = GlossaryBatchProcessor(worker)
        task = ('test', ('glossary_batch_task', self.src, tuple(self.plan.members), {}))
        with patch('gemini_translator.api.config.default_glossary_prompt', return_value='{text}'), \
             patch('gemini_translator.api.config.internal_prompts', return_value={}):
            result = asyncio.run(processor.execute(task))
        self.assertTrue(result[1])
        stream_call.assert_awaited_once()
        setup_arg, turns_arg, _ = stream_call.await_args.args
        self.assertIsNone(setup_arg)
        self.assertEqual(len(turns_arg), 1)
        self.assertNotIn('[[[HERMES_GLOSSARY_DATA_START]]]', turns_arg[0])

    def test_ambiguous_number(self):
        with self.assertRaisesRegex(ValueError, 'Неоднозначный'):
            prepare_pairs(self.src, self.left, self.dst, [*self.right, 'other/ch1.html'])

    def test_dry_run_uses_combined_sizes(self):
        with patch.object(cli, 'HeadlessRuntime', side_effect=AssertionError):
            result = cli.command_glossary(self.args('--dry-run', '--task-size', str(max(self.plan.sizes.values()))))
        self.assertEqual(result['tasks'], 2)
        self.assertEqual(result['pair_chars'], sum(self.plan.sizes.values()))
        self.assertEqual(sorted(result['skipped_no_translation']), [2, 4])
        self.assertFalse(self.out.exists())
        self.assertFalse((self.root / 'project').exists())

    def test_no_pairs(self):
        result = cli.command_glossary(self.args('--chapter', 'chapter_02.xhtml'))
        self.assertFalse(result['ok'])
        self.assertEqual(result['status'], 'no_pairs')
        self.assertFalse(self.out.exists())

    def process(self, response, paired=True):
        manager = Mock()
        manager.fetch_and_clean_glossary.return_value = []
        manager.save_glossary_batch.return_value = dict(total=1, new=1, updated=0)
        worker = SimpleNamespace(worker_id='test', task_manager=manager, _post_event=Mock(),
            prompt_builder=PromptBuilder('', Mock(), False),
            glossary_generation_prompt=translation_prompt() if paired else '{text}',
            glossary_translation_epub=self.dst if paired else None,
            glossary_translation_members=self.plan.members)
        processor = GlossaryBatchProcessor(worker)
        api = AsyncMock(return_value=json.dumps(response, ensure_ascii=False))
        task = ('test', ('glossary_batch_task', self.src, tuple(self.plan.members), {}))
        with patch.object(processor, '_execute_api_call', api), \
             patch('gemini_translator.api.config.default_glossary_prompt', return_value='{text}'), \
             patch('gemini_translator.api.config.internal_prompts', return_value={}):
            result = asyncio.run(processor.execute(task))
        self.assertTrue(result[1])
        api.assert_awaited_once()
        call = api.await_args
        assert call is not None
        return manager.save_glossary_batch, call.args[0]

    def test_prompt_and_literal_terms(self):
        save, prompt = self.process({'杜克': {'rus': 'Иван Петров'}, '山': {'rus': 'Огонь'},
                                     '火': {'rus': 'Пламя'}, '巫阵': {'rus': 'Гора'}})
        self.assertIn('### Задача', prompt)
        self.assertIn('### Режим: готовый перевод', prompt)
        self.assertIn('каноническую форму в именительном падеже', prompt)
        self.assertNotIn('копируй дословно из русского текста этой же главы', prompt)
        self.assertIn('ADMISSION THRESHOLD', prompt)
        self.assertEqual(save.call_args.kwargs['glossary_list'],
                         [{'original': '杜克', 'rus': 'Иван Петров', 'note': ''}])

    def test_invalid_answer_is_not_empty(self):
        with self.assertRaises(ValidationFailedError):
            self.process({'山': {'rus': 'Огонь'}})
        save, _ = self.process({})
        save.assert_not_called()

    def test_source_only(self):
        save, prompt = self.process({}, paired=False)
        self.assertNotIn('Иван', prompt)
        self.assertIn('火', prompt)
        save.assert_not_called()

    def test_export_requires_finished_queue(self):
        curated = {'山': {'rus': 'Гора', 'seen': [1]}}
        self.out.write_text(json.dumps(curated), encoding='utf-8')
        runtime = Mock()
        app = runtime.bootstrap.return_value
        app.task_manager.fetch_and_clean_glossary.return_value = [
            {'original': '山', 'rus': 'Холм'}, {'original': '火', 'rus': 'Огонь'}]
        with patch.object(cli, 'HeadlessRuntime', return_value=runtime), \
             patch.object(cli, '_project_manager'), patch.object(cli, 'build_session_settings', return_value={}), \
             patch.object(cli, 'CliSessionObserver') as observer:
            for n in (0, 1):
                observer.return_value.result_payload.return_value = dict(
                    finished=True, timed_out=False, queue={'completed': n, 'pending': 1-n})
                result = cli.command_glossary(self.args())
                self.assertEqual(result['ok'], bool(n))
                data = json.loads(self.out.read_text(encoding='utf-8'))
                self.assertEqual(data['山'], curated['山'])
                self.assertEqual('火' in data, bool(n))
                if not n:
                    self.assertEqual(result['status'], 'incomplete')
                else:
                    self.assertEqual(data['火']['rus'], 'Огонь')
                    self.assertEqual(result['export']['added'], 1)
