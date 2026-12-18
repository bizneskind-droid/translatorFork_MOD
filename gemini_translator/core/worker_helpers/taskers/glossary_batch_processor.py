# -*- coding: utf-8 -*-

import zipfile
import json
import time
import re

_CJK_RE = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]')
_GLOSSARY_DATA_START = '[[[HERMES_GLOSSARY_DATA_START]]]'
_GLOSSARY_DATA_END = '[[[HERMES_GLOSSARY_DATA_END]]]'
_STREAM_TURN_PREFIX = (
    "STREAM TRANSPORT: Apply the extraction task already given to only the "
    "chapter pair(s) in this message. Return the requested JSON for these "
    "chapter(s) only.\n"
)


def _turn_payload_bytes(content, handler):
    directive = getattr(handler, '_NO_TOOLS_ONLY_DIRECTIVE', '') or ''
    return len(json.dumps(content + directive, ensure_ascii=False).encode('utf-8'))


def _build_glossary_stream_turns(user_prompt, chapter_payloads, handler):
    if user_prompt.count(_GLOSSARY_DATA_START) != 1 or user_prompt.count(_GLOSSARY_DATA_END) != 1:
        raise ValidationFailedError('В собранном glossary prompt не найдены уникальные маркеры данных.')
    start = user_prompt.index(_GLOSSARY_DATA_START)
    end = user_prompt.index(_GLOSSARY_DATA_END)
    if end < start:
        raise ValidationFailedError('Маркеры данных glossary prompt идут в неверном порядке.')
    payload = user_prompt[start + len(_GLOSSARY_DATA_START):end]
    expected = '\n\n-----\n\n'.join(chapter_payloads)
    if expected not in payload:
        raise ValidationFailedError('Собранные главы не найдены внутри glossary data markers.')

    max_turn_bytes = int(getattr(handler, 'glossary_stream_max_turn_bytes', 170 * 1024))
    setup_prompt = user_prompt[:start] + user_prompt[end + len(_GLOSSARY_DATA_END):]
    setup_prompt += (
        "\n\nSTREAM TRANSPORT: This is the shared-prompt setup turn. "
        "The chapter data is intentionally omitted. Wait for the following user turns "
        "containing chapter data and apply the task above to each turn."
    )
    if _turn_payload_bytes(setup_prompt, handler) > max_turn_bytes:
        raise ValidationFailedError(
            f'setup-промпт glossary stream превышает лимит {max_turn_bytes} байт '
            '(уменьшите контекстный глоссарий или промпт).'
        )
    marker = '<processing_target>'
    close_marker = '</processing_target>'

    chapter_prompts = []
    chapter_batches = []
    current_payloads = []
    current_indices = []

    def append_batch():
        text = '\n\n-----\n\n'.join(current_payloads)
        chapter_prompts.append(
            f'{_STREAM_TURN_PREFIX}{marker}\n{text}\n{close_marker}'
        )
        chapter_batches.append(list(current_indices))

    for index, chapter_text in enumerate(chapter_payloads):
        candidate_payloads = current_payloads + [chapter_text]
        candidate = '\n\n-----\n\n'.join(candidate_payloads)
        candidate_message = f'{_STREAM_TURN_PREFIX}{marker}\n{candidate}\n{close_marker}'
        if current_payloads and _turn_payload_bytes(candidate_message, handler) > max_turn_bytes:
            append_batch()
            current_payloads = []
            current_indices = []
            candidate_message = f'{_STREAM_TURN_PREFIX}{marker}\n{chapter_text}\n{close_marker}'
        if _turn_payload_bytes(candidate_message, handler) > max_turn_bytes:
            raise ValidationFailedError(
                f'Одна глава превышает лимит glossary stream {max_turn_bytes} байт.'
            )
        current_payloads.append(chapter_text)
        current_indices.append(index)
    if current_payloads:
        append_batch()
    return setup_prompt, chapter_prompts, chapter_batches

from bs4 import BeautifulSoup

from .base_processor import BaseTaskProcessor
from gemini_translator.api.errors import ValidationFailedError, PartialGenerationError
from gemini_translator.utils.text import clean_html_content, repair_json_string
from gemini_translator.utils.language_tools import SmartGlossaryFilter
from gemini_translator.api import config as api_config


class GlossaryBatchProcessor(BaseTaskProcessor):
    async def execute(self, task_info, use_stream=False):
        task_id, task_payload = task_info

        try:
            task_payload[0]
            epub_path_or_object = task_payload[1]
            chapter_paths = task_payload[2]
            task_payload[3:]
        except IndexError:
            raise ValueError(f"Некорректный формат задачи glossary_batch_task: {task_payload}")

        log_prefix = f"Глоссарий для пакета из {len(chapter_paths)} глав"

        pairs = []
        chapter_payloads = []
        try:
            translation = getattr(self.worker, 'glossary_translation_epub', None)
            if translation:
                from gemini_translator.glossary_pairs import read_pairs
                mapping = self.worker.glossary_translation_members
                members = {name: mapping[name] for name in chapter_paths}
                pairs = [pair for _, pair in read_pairs(epub_path_or_object, translation, members)]
                processed_parts = [pair.render() for pair in pairs]
                chapter_payloads = list(processed_parts)
            else:
                processed_parts = []
                with open(epub_path_or_object, 'rb') as stream, zipfile.ZipFile(stream) as zf:
                    for chapter_path in chapter_paths:
                        raw_html = zf.read(chapter_path).decode('utf-8', 'ignore')
                        body = BeautifulSoup(raw_html, 'html.parser').body
                        processed_parts.append(body.get_text(separator='\n', strip=True) if body else raw_html)
                chapter_payloads = list(processed_parts)
            full_text_for_api = '\n\n-----\n\n'.join(processed_parts)

            if not full_text_for_api.strip():
                return task_info, True, 'SUCCESS', "Пакет для задачи пуст"
        except Exception as e:
            raise RuntimeError(f"Не удалось извлечь и обработать данные для задачи глоссария: {e}")

        settings_for_prompt = {
            'glossary_generation_prompt': getattr(self.worker, 'glossary_generation_prompt', api_config.default_glossary_prompt()),
            'send_notes_in_sequence': getattr(self.worker, 'send_notes_in_sequence', True),
            'glossary_merge_mode': getattr(self.worker, 'glossary_merge_mode', 'supplement'),
            'initial_glossary_list': getattr(self.worker, 'initial_glossary_list', []),
            'system_instruction': getattr(self.worker, 'system_instruction', None),
            'glossary_is_paired': bool(getattr(self.worker, 'glossary_translation_epub', None)),
        }

        handler = getattr(self.worker, 'api_handler_instance', None)
        use_glossary_stream = bool(
            chapter_payloads and getattr(handler, 'supports_glossary_stream', False)
        )
        user_prompt, _, _, log_info, full_context_glossary = self.worker.prompt_builder.prepare_for_glossary_generation(
            full_text_for_api,
            settings=settings_for_prompt,
            task_manager=self.worker.task_manager,
            text_placeholder=(_GLOSSARY_DATA_START, _GLOSSARY_DATA_END)
            if use_glossary_stream else None,
        )

        if log_info:
            task_name = self.worker.task_manager._get_task_display_name(task_payload)
            filtered_count = log_info.get('used_for_context', 0)
            total_count = log_info.get('total_in_db', 0)
            log_msg = f"[CONTEXT] Для задачи '{task_name}' в промпт добавлено {filtered_count} релевантных терминов из {total_count}."
            self.worker._post_event('log_message', {'message': log_msg})

        raw_response = ""
        json_text = ""
        response_pair_scopes = {}
        try:
            operation_context = self._build_operation_context(
                task_info,
                action='generate_glossary',
                chapters=chapter_paths,
                task_type='glossary_batch_task',
            )
            if use_glossary_stream:
                max_turn_bytes = int(getattr(handler, 'glossary_stream_max_turn_bytes', 170 * 1024))
                plain_prompt = user_prompt.replace(_GLOSSARY_DATA_START, '').replace(_GLOSSARY_DATA_END, '')
                if _turn_payload_bytes(plain_prompt, handler) <= max_turn_bytes:
                    setup_prompt = None
                    chapter_prompts = [plain_prompt]
                    chapter_batches = [list(range(len(chapter_payloads)))]
                else:
                    setup_prompt, chapter_prompts, chapter_batches = _build_glossary_stream_turns(
                        user_prompt, chapter_payloads, handler
                    )
                with self.worker.debug_operation_context(operation_context):
                    turn_responses = await handler.call_glossary_stream(
                        setup_prompt, chapter_prompts, log_prefix
                    )
                if len(turn_responses) != len(chapter_batches):
                    raise ValidationFailedError(
                        f'agy glossary stream вернул {len(turn_responses)} ответов вместо {len(chapter_batches)}.'
                    )
                merged_response = {}
                for turn_index, turn_response in enumerate(turn_responses):
                    turn_json = clean_html_content(turn_response)
                    try:
                        turn_data = json.loads(turn_json)
                    except json.JSONDecodeError as exc:
                        repaired = repair_json_string(turn_json)
                        try:
                            turn_data = json.loads(repaired) if repaired else None
                        except json.JSONDecodeError:
                            turn_data = None
                    if not isinstance(turn_data, dict):
                        raise ValidationFailedError(
                            'agy glossary stream вернул невалидный JSON главы.'
                        )
                    for key, value in turn_data.items():
                        if key in merged_response and merged_response[key] != value:
                            self._raise_validation_error(
                                f'agy вернул конфликтующие записи для ключа {key!r} из разных ходов.',
                                turn_response,
                            )
                        merged_response[key] = value
                    scoped_payloads = chapter_batches[turn_index]
                    if pairs:
                        scoped_pairs = [pairs[index] for index in scoped_payloads]
                        for key in turn_data:
                            response_pair_scopes.setdefault(key, []).extend(scoped_pairs)
                raw_response = json.dumps(merged_response, ensure_ascii=False)
            else:
                raw_response = await self._execute_api_call(
                    user_prompt,
                    log_prefix,
                    task_info=task_info,
                    operation_context=operation_context,
                    allow_incomplete=True,
                    use_stream=use_stream
                )
            json_text = clean_html_content(raw_response)
        except PartialGenerationError as e:
            self.worker._post_event('log_message', {'message': "[WARN] Ответ JSON оборван. Запускаю протокол 'Феникс'..."})
            partial_clean = clean_html_content(e.partial_text)
            repaired_json = repair_json_string(partial_clean)
            if repaired_json:
                self.worker._post_event('log_message', {'message': "[SUCCESS] 'Феникс' восстановил валидную часть JSON!"})
                json_text = repaired_json
            else:
                self._raise_validation_error(
                    f"Не удалось получить JSON из частичного ответа API. Исходная ошибка: {e}",
                    getattr(e, 'partial_text', '') or raw_response
                )

        try:
            parsed_glossary_dict = None
            try:
                parsed_glossary_dict = json.loads(json_text)
            except json.JSONDecodeError as e:
                repaired_json_text = repair_json_string(json_text)
                if repaired_json_text:
                    try:
                        parsed_glossary_dict = json.loads(repaired_json_text)
                    except json.JSONDecodeError:
                        pass
                if parsed_glossary_dict is None:
                    self._raise_validation_error(
                        f"Не удалось восстановить JSON. Ошибка: {e}",
                        raw_response or json_text
                    )

            if not isinstance(parsed_glossary_dict, dict):
                self._raise_validation_error(
                    "Ответ от AI не является словарем JSON.",
                    raw_response or json_text
                )

            pre_validated_glossary_list = []
            force_accept = getattr(self.worker, "force_accept", False)

            for original, value in parsed_glossary_dict.items():
                if not isinstance(original, str) or not isinstance(value, dict):
                    continue
                raw_rus = value.get("rus") or value.get("translation") or ""
                if not raw_rus:
                    continue
                candidate_pairs = response_pair_scopes.get(original) or pairs
                if pairs and (not isinstance(raw_rus, str) or not any(
                        pair.contains(original, raw_rus) for pair in candidate_pairs)):
                    continue
                rus = raw_rus if pairs else str(raw_rus).replace('—', '–')
                note = str(value.get("note", "")).replace('—', '–')
                if not force_accept and not re.search(r'[а-яА-ЯёЁ]', rus) and not re.search(r'[а-яА-ЯёЁ]', note):
                    continue
                if not force_accept and _CJK_RE.search(rus):
                    continue
                pre_validated_glossary_list.append({"original": original, "rus": rus, "note": note})

            if not pre_validated_glossary_list:
                if pairs and parsed_glossary_dict:
                    self._raise_validation_error(
                        'Ни один термин ответа не прошёл проверку по паре оригинал + перевод.',
                        raw_response or json_text,
                    )
                return task_info, True, 'SUCCESS', "AI не вернул валидных терминов."

            truly_validated_glossary_list = []
            if not pairs and not force_accept:
                text_validator = SmartGlossaryFilter()
                ai_glossary_as_dict = {
                    item['original']: {'rus': item['rus'], 'note': item['note']}
                    for item in pre_validated_glossary_list
                    if item.get('original')
                }
                found_terms_dict = text_validator.filter_glossary_for_text(
                    full_glossary=ai_glossary_as_dict,
                    text=full_text_for_api,
                    fuzzy_threshold=99,
                    use_jieba_for_glossary_search=self.worker.context_manager.use_jieba_for_glossary,
                    find_embedded_subterms=True
                )
                truly_validated_glossary_list = [
                    term_data for term_data in pre_validated_glossary_list
                    if term_data.get('original') in found_terms_dict
                ]
                discarded_count = len(pre_validated_glossary_list) - len(truly_validated_glossary_list)
                if discarded_count > 0:
                    self.worker._post_event('log_message', {'message': f"🔎 [Глоссарий] Отфильтровано {discarded_count} терминов (нет в тексте)."})
            else:
                truly_validated_glossary_list = pre_validated_glossary_list

            new_terms_limit = getattr(self.worker, 'new_terms_limit', 0)
            merge_mode = settings_for_prompt.get('glossary_merge_mode', 'supplement')
            num_updated_override = None
            if truly_validated_glossary_list and new_terms_limit and new_terms_limit > 0:
                existing_originals_set = {
                    str(term.get('original')).strip().lower()
                    for term in full_context_glossary
                    if term.get('original') and str(term.get('original')).strip()
                }
                updated_terms, new_terms = [], []
                for term in truly_validated_glossary_list:
                    normalized_original = str(term.get('original') or '').strip().lower()
                    if normalized_original in existing_originals_set:
                        updated_terms.append(term)
                    else:
                        new_terms.append(term)
                limited_new_terms = new_terms[:new_terms_limit]
                if len(new_terms) > len(limited_new_terms):
                    self.worker._post_event('log_message', {'message': f"📖 [Глоссарий] Лимит в {new_terms_limit} новых терминов. Отброшено: {len(new_terms) - len(limited_new_terms)}."})
                if merge_mode == 'supplement':
                    updated_terms = []
                    num_updated_override = len(updated_terms)
                truly_validated_glossary_list = updated_terms + limited_new_terms

            if truly_validated_glossary_list:
                stats = self.worker.task_manager.save_glossary_batch(
                    task_id=str(task_id),
                    timestamp=time.time(),
                    chapters_json=json.dumps(task_payload[2] if len(task_payload) > 2 else []),
                    glossary_list=truly_validated_glossary_list
                )
                wid_short = self.worker.worker_id[-4:]
                final_msg = ""
                if merge_mode == 'update':
                    final_msg = f"✅ …{wid_short}: Обработано {stats['total']}. Обновлено: {stats['updated']}, Новых: {stats['new']}."
                elif merge_mode == 'supplement':
                    updated_count = num_updated_override if num_updated_override is not None else stats['updated']
                    if stats['new'] > 0:
                        final_msg = f"✅ …{wid_short}: Найдено {stats['new']} новых терминов (дубликатов: {updated_count})."
                    else:
                        final_msg = f"✅ …{wid_short}: Новых терминов не найдено (все {updated_count} уже были в базе)."
                else:
                    final_msg = f"✅ …{wid_short}: Записано {stats['total']} терминов (уникальных: {stats['new']})."
                self.worker._post_event('log_message', {'message': final_msg})

            return task_info, True, 'glossary_success', "Задача глоссария успешно завершена."

        except (json.JSONDecodeError, ValueError) as e:
            self._raise_validation_error(
                f"Не удалось распарсить или обработать JSON: {e}",
                raw_response or json_text
            )
