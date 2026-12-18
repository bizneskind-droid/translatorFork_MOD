import zipfile
import re
import json
import os

from bs4 import BeautifulSoup, NavigableString

# --- Импорты из нашего проекта ---
from gemini_translator.api import config as api_config

from gemini_translator.utils.text import (
    prettify_html_for_ai, 
    safe_format,
    process_body_tag
)
from gemini_translator.utils.epub_json import (
    build_batch_translation_payload,
    build_transport_payload,
    build_translation_payload,
)
from gemini_translator.utils.glossary_tools import GlossaryAggregator
from gemini_translator.utils.helpers import TokenCounter

class SequentialReferenceMissing(ValueError):
    """Sequential-перевод требует опору предыдущей главы, а её нет.

    Наследник ValueError намеренно: воркер оборачивает только
    (ValidationFailedError, PartialGenerationError, ValueError) — любой другой
    тип исключения уходил в легаси-путь и переводил главу ВСЛЕПУЮ, без опоры
    (так ушла глава 300). Плюс к этому ErrorAnalyzer считает эту ошибку
    неповторяемой (SEQUENTIAL_REFERENCE_MISSING).
    """


class PromptBuilder:
    BOUNDARY_MARKER = "<!-- {chapter_id} -->"
    MEDIA_PLACEHOLDER = "<!-- MEDIA_{index} -->"
    JSON_CONTRACT = """
### TRANSPORT OVERRIDE: STRUCTURED JSON
Any earlier instruction about returning raw HTML is overridden by this contract.
- The source fragment is encoded as compact JSON, not as literal HTML markup.
- Translate only string values in `x` and string items inside `a`.
- Preserve every key, tag marker, array length, nesting level and document order exactly.
- Do not change `t`, `h`, `k`, `o`, `m`, `doc`, `v` or any array structure.
- Return ONLY one valid JSON object, without markdown fences and without explanations.
""".strip()
    JSON_BATCH_CONTRACT = """
### TRANSPORT OVERRIDE: STRUCTURED JSON BATCH
Any earlier instruction about raw HTML or chapter boundary markers is overridden by this contract.
- The payload contains `documents`, each document is one compact JSON chapter fragment.
- Preserve document order and every nested array/object structure exactly.
- Translate only `x` and string items inside `a`.
- Return ONLY one valid JSON object with the same top-level `documents` array.
""".strip()

    def __init__(
        self,
        custom_prompt,
        context_manager,
        use_system_instruction,
        sequential_mode=False,
        project_manager=None,
        provider_file_suffix=None,
        sequential_chapter_order=None,
        sequential_chain_starts=None,
        sequential_reference_char_limit=60000,
    ):
        self.custom_prompt = custom_prompt
        self.context_manager = context_manager
        self.use_system_instruction = use_system_instruction
        self.sequential_mode = bool(sequential_mode)
        self.project_manager = project_manager
        self.provider_file_suffix = provider_file_suffix
        self.sequential_chapter_order = list(sequential_chapter_order or [])
        self.sequential_chain_starts = {
            self._normalize_chapter_path(path)
            for path in (sequential_chain_starts or [])
            if self._normalize_chapter_path(path)
        }
        self.sequential_reference_char_limit = max(0, int(sequential_reference_char_limit or 0))
        # Начало КНИГИ — первая глава порядка цепочки. Только у неё опоры нет
        # по определению; всё, что ниже, обязано опираться на предыдущую главу.
        self.sequential_book_start = (
            self._normalize_chapter_path(self.sequential_chapter_order[0])
            if self.sequential_chapter_order else ""
        )
        self.system_instruction = None
        self.media_map = {}

    def _effective_translation_prompt(self):
        # В sequential-режиме приоритет у пользовательского промпта: файл проекта
        # (--prompt-file) должен работать и с контекстом предыдущей главы.
        # Дефолтный sequential-промпт — фолбэк, если custom prompt не задан
        # или в нём нет плейсхолдера {previous_chapter_reference}.
        if self.sequential_mode:
            custom = (self.custom_prompt or "").strip()
            if custom and "{previous_chapter_reference}" in custom:
                return custom
            return api_config.default_sequential_prompt()
        return self.custom_prompt

    def _normalize_chapter_path(self, chapter_path):
        return str(chapter_path or "").replace("\\", "/").strip()

    def _previous_chapter_for(self, current_chapters_list=None):
        if not self.sequential_mode or not current_chapters_list:
            return None

        first_current = None
        for item in current_chapters_list:
            item_norm = self._normalize_chapter_path(item)
            if item_norm:
                first_current = item_norm
                break
        if not first_current:
            return None
        # Старт цепочки — только самая первая глава всей цепочки
        # (sequential_chain_starts[0]), а не «начало этой пачки»: пачка может
        # начинаться с середины, и опору у неё забирать нельзя.
        chain_start = ""
        for path in self.sequential_chain_starts:
            chain_start = path
            break
        if first_current == chain_start:
            return None

        normalized_order = [
            self._normalize_chapter_path(path)
            for path in self.sequential_chapter_order
            if self._normalize_chapter_path(path)
        ]
        try:
            current_index = normalized_order.index(first_current)
        except ValueError:
            # Главы нет в порядке цепочки: опоры не найти. Молча «без контекста» нельзя —
            # это и есть тихая деградация, поэтому отказ (ловится в _build_previous_chapter_reference).
            return None

        if current_index <= 0:
            return None
        return normalized_order[current_index - 1]

    def _load_translation_reference(self, previous_chapter_path):
        if not previous_chapter_path or not self.project_manager:
            return ""

        try:
            versions = self.project_manager.get_versions_for_original(previous_chapter_path)
        except Exception:
            versions = {}
        if not isinstance(versions, dict):
            versions = {}

        rel_path = ""
        if self.provider_file_suffix:
            rel_path = versions.get(self.provider_file_suffix, "")
        if not rel_path:
            for candidate in versions.values():
                if candidate:
                    rel_path = candidate
                    break
        if not rel_path:
            # Файла в проекте нет — единственный источник ссылки мастер-EPUB.
            return self._load_master_epub_reference(previous_chapter_path)

        if os.path.isabs(rel_path):
            reference_path = rel_path
        else:
            project_folder = getattr(self.project_manager, "project_folder", "")
            reference_path = os.path.join(project_folder, rel_path.replace("/", os.sep))

        # Опора — ТОЛЬКО опубликованная книга (мастер-EPUB). Файл проекта — черновик
        # непроверенного/неопубликованного прогона; подставлять его молча нельзя.
        # Нет главы в мастере — отказ (SequentialReferenceMissing выше), а не подмена.
        # Вернуть проект как источник: env TRANSLATOR_SEQUENTIAL_ALLOW_PROJECT_REFERENCE=1.
        reference_text = self._load_master_epub_reference(previous_chapter_path)
        if not reference_text and os.environ.get("TRANSLATOR_SEQUENTIAL_ALLOW_PROJECT_REFERENCE") == "1":
            try:
                with open(reference_path, "r", encoding="utf-8") as reference_file:
                    reference_text = reference_file.read()
            except OSError:
                return ""
        if not reference_text:
            return ""

        if self.sequential_reference_char_limit and len(reference_text) > self.sequential_reference_char_limit:
            omitted = len(reference_text) - self.sequential_reference_char_limit
            reference_text = (
                reference_text[-self.sequential_reference_char_limit:]
                + f"\n\n[previous chapter reference truncated: {omitted} chars omitted from the beginning]"
            )

        return f"Previous translated chapter: {previous_chapter_path}\n\n{reference_text}"

    def _load_master_epub_reference(self, previous_chapter_path):
        """Ссылка на предыдущую главу из мастер-EPUB (актуальнее правок в проекте).

        env: TRANSLATOR_SEQUENTIAL_MASTER_EPUB=<путь к мастер-EPUB>
        Внутренний путь главы: TRANSLATOR_SEQUENTIAL_MASTER_PREFIX (по умолчанию EPUB/),
        при отсутствии файла пробуются map.json проекта и голый номер главы.
        """
        master_path = os.environ.get("TRANSLATOR_SEQUENTIAL_MASTER_EPUB", "").strip()
        if not master_path or not os.path.isfile(master_path):
            return ""
        prefix = os.environ.get("TRANSLATOR_SEQUENTIAL_MASTER_PREFIX", "EPUB/")
        candidates = []
        name = self._normalize_chapter_path(previous_chapter_path)
        if name:
            candidates.append(name)
            candidates.append(prefix + os.path.basename(name))
        try:
            import json as _json
            project_folder = getattr(self.project_manager, "project_folder", "")
            map_path = os.path.join(project_folder, "map.json") if project_folder else ""
            if map_path and os.path.isfile(map_path):
                with open(map_path, "r", encoding="utf-8") as map_file:
                    mapping = _json.load(map_file)
                mapping = mapping.get("files", mapping) if isinstance(mapping, dict) else {}
                for key in list(mapping.keys()):
                    if self._normalize_chapter_path(key).endswith(os.path.basename(name)):
                        candidates.append(key)
        except Exception:
            pass
        try:
            with zipfile.ZipFile(master_path) as master_zip:
                names = set(master_zip.namelist())
                for candidate in candidates:
                    if candidate in names:
                        html_text = master_zip.read(candidate).decode("utf-8", errors="ignore")
                        return self._html_to_reference_text(html_text)
        except Exception:
            return ""
        return ""

    @staticmethod
    def _html_to_reference_text(html_text):
        try:
            soup = BeautifulSoup(html_text, "html.parser")
            body = soup.body or soup
            # Заголовки книги дублируются первым <p> (баг сборки EPUB):
            # их тексты и <title> отбрасываем, чтобы ссылка не начиналась дважды с названия главы.
            heading_texts = set()
            for tag in body.find_all(["h1", "h2", "h3", "title"]):
                value = tag.get_text(" ", strip=True)
                if value:
                    heading_texts.add(" ".join(value.split()))
            lines = []
            for block in body.find_all(["p", "h1", "h2", "h3", "li"]):
                text = block.get_text(" ", strip=True)
                if not text:
                    continue
                if block.name == "p" and " ".join(text.split()) in heading_texts:
                    continue
                lines.append(text)
            return "\n\n".join(lines)
        except Exception:
            return re.sub(r"<[^>]+>", " ", html_text).strip()

    def _build_previous_chapter_reference(self, current_chapters_list=None):
        if not self.sequential_mode:
            # `--mode batch` перетирает sequential_translation из settings-json
            # ПОСЛЕ него, поэтому режим выключен, а цепочка объявлена. Раньше
            # здесь молча возвращался None: глава уходила переводиться без опоры
            # (инцидент 300-й). Отказ — если глава не объявлена стартом цепочки.
            for item in current_chapters_list or []:
                cur = self._normalize_chapter_path(item)
                if not cur or cur in set(self.sequential_chain_starts or []):
                    continue
                if self._load_translation_reference(cur):
                    raise SequentialReferenceMissing(
                        f"Sequential translation: {cur!r} не старт цепочки, но sequential "
                        f"выключен (--mode перетёр его после settings-json) — опора не подана. "
                        f"Перевод без контекста запрещён."
                    )
                break
            return None
        previous_chapter = self._previous_chapter_for(current_chapters_list)
        if not previous_chapter:
            # Без опоры, хотя sequential включён: глава не первая, а предыдущей
            # нет. Причины — старт пачки с середины (пачка 224-225 при цепочке
            # от 223) или битый порядок. Легально только начало книги.
            first_path = next((self._normalize_chapter_path(x)
                               for x in (current_chapters_list or []) if x), "")
            order_all = [self._normalize_chapter_path(x) for x in self.sequential_chapter_order
                         if self._normalize_chapter_path(x)]
            if first_path and first_path in order_all and order_all.index(first_path) > 0:
                prev_declared = order_all[order_all.index(first_path) - 1]
                if self._load_translation_reference(prev_declared):
                    raise SequentialReferenceMissing(
                        f"Sequential translation: у главы {first_path!r} объявлена опора "
                        f"{prev_declared!r}, но sequential выключен (--mode перетёр "
                        f"sequential_translation из settings-json): опора не подана. "
                        f"Перевод без контекста запрещён."
                    )
            # Опоры нет по определению ТОЛЬКО у начала книги. Раньше легальным
            # считалось «эта глава объявлена стартом цепочки», а старт задаём мы
            # же (bookpipe/settings_json) — и ошибка в старте молча обнуляла
            # контекст: глава 300 ушла без опоры 299, промпт получил заглушку.
            first = None
            for item in current_chapters_list or []:
                norm = self._normalize_chapter_path(item)
                if norm:
                    first = norm
                    break
            # Отказ — только когда глава объявлена стартом, хотя в порядке цепочки
            # у неё ЕСТЬ предыдущая глава: её и должны были подать опорой.
            # Легальны два случая: самое начало книги (order[0]) и старт прогона
            # с середины книги, когда у предыдущей главы опоры физически нет,
            # потому что мастер ещё пуст (книга с нуля) — пачка 224-225 при
            # цепочке от 223. Инцидент: глава 300 стартовала при цепочке от 299
            # и получила заглушку вместо опоры.
            order = [self._normalize_chapter_path(x) for x in self.sequential_chapter_order
                     if self._normalize_chapter_path(x)]
            # Старт прогона (главы нет в объявленном порядке) — легально: это
            # первый перевод пачки, опираться физически не на что.
            if first not in order:
                return "NO PREVIOUS TRANSLATED CHAPTER AVAILABLE."
            prev = order[order.index(first) - 1] if order.index(first) > 0 else None
            if prev is not None and first != order[0]:
                raise SequentialReferenceMissing(
                    f"Sequential translation: chapter {first!r} объявлена стартом цепочки, "
                    f"хотя в книге перед ней идёт {prev!r}: это потеря опоры, а не начало "
                    f"книги. Перевод без контекста запрещён."
                )
            return "NO PREVIOUS TRANSLATED CHAPTER AVAILABLE."
        reference_text = self._load_translation_reference(previous_chapter)
        if not reference_text:
            # Sequential обещал контекст предыдущей главы, а взять его неоткуда:
            # молча переводить без опоры нельзя — падаем до запроса к модели.
            raise SequentialReferenceMissing(
                f"Sequential translation: no reference for previous chapter "
                f"{previous_chapter!r} (neither project versions nor master EPUB have it). "
                f"Refusing to translate without the promised context."
            )
        return reference_text

    def _replace_media_with_placeholders(self, html_content, return_maps=False):
        if not html_content:
            return (({}, {}), "") if return_maps else ""

        media_map, link_map = {}, {}
        soup = BeautifulSoup(html_content, 'html.parser')

        def analyze_position(tag):
            """Определяет позицию тега внутри родителя: START, END или MIDDLE."""
            parent = tag.parent
            if not parent: return 'MIDDLE'
            
            # Проверяем соседей, игнорируя пустые строки
            prev_sib = tag.previous_sibling
            while prev_sib and isinstance(prev_sib, NavigableString) and not prev_sib.strip():
                prev_sib = prev_sib.previous_sibling
            
            next_sib = tag.next_sibling
            while next_sib and isinstance(next_sib, NavigableString) and not next_sib.strip():
                next_sib = next_sib.next_sibling

            if not prev_sib and next_sib: return 'START'
            if prev_sib and not next_sib: return 'END'
            if not prev_sib and not next_sib: return 'SOLO' # Единственный ребенок
            return 'MIDDLE'

        # --- 1. МЕДИА (Картинки) ---
        media_tags = soup.find_all(['img', 'svg', 'picture'])
        for i, media_tag in enumerate(media_tags):
            placeholder = self.MEDIA_PLACEHOLDER.format(index=i)
            
            parent_name = media_tag.parent.name if media_tag.parent else 'body'
            rel_pos = analyze_position(media_tag)

            media_map[placeholder] = {
                'tag_str': str(media_tag),
                'parent_tag': parent_name,
                'rel_pos': rel_pos
            }
            
            if not return_maps:
                media_tag.replace_with(BeautifulSoup(placeholder, 'html.parser'))
        
        # --- 2. ССЫЛКИ ---
        link_tags = soup.find_all('a')
        placeholder_counter = 0
        
        for link_tag in link_tags:
            placeholder_id = f"link_{placeholder_counter}"
            
            # Эвристика экономии токенов: пропускаем мелкие ссылки
            original_attrs_len = len(str(link_tag)) - len(link_tag.decode_contents()) - 5
            new_attr_len = len(f'id="{placeholder_id}"')
            if (original_attrs_len - new_attr_len) < 10:
                continue

            placeholder_counter += 1
            
            parent_name = link_tag.parent.name if link_tag.parent else 'body'
            rel_pos = analyze_position(link_tag)

            link_map[placeholder_id] = {
                'tag_str': str(link_tag), 
                'text': link_tag.get_text(),
                'parent_tag': parent_name, # <-- Записываем тип родителя (h1, p...)
                'rel_pos': rel_pos         # <-- Записываем позицию (START, END...)
            }

            if not return_maps:
                link_tag.attrs = {}
                link_tag['id'] = placeholder_id
        
        if return_maps:
            return media_map, link_map
        else:
            self.media_map = media_map
            self.link_map = link_map
            return str(soup)

    def prepare_for_glossary_generation(
        self, combined_text: str, settings: dict, task_manager, *, text_placeholder=None
    ) -> tuple:
        """
        Готовит промпт для генерации глоссария.
        Динамически собирает примеры ({examples}) в зависимости от языка текста.
        """
        prompt_template = settings.get('glossary_generation_prompt', api_config.default_glossary_prompt())
        include_notes = settings.get('send_notes_in_sequence', True)
        is_supplement = settings.get('glossary_merge_mode', 'supplement') == 'supplement'

        log_info = {}
        
        # --- 1. БЛОК ПОЛУЧЕНИЯ ДАННЫХ (SQL-Optimized) ---
        full_context_glossary = []
        try:
            merge_mode = settings.get('glossary_merge_mode', 'supplement')
            db_terms = task_manager.fetch_and_clean_glossary(mode=merge_mode)
            initial_glossary = settings.get('initial_glossary_list', [])
            
            if initial_glossary:
                
                aggregator = GlossaryAggregator(initial_glossary, merge_mode)
                full_context_glossary = aggregator.merge(db_terms)
            else:
                full_context_glossary = db_terms
                
            if db_terms:
                log_info['total_in_db'] = len(db_terms)
        except Exception as e:
            print(f"[PROMPT BUILDER ERROR] Не удалось получить контекст из БД: {e}")
            full_context_glossary = settings.get('initial_glossary_list', [])
    
        # --- 2. БЛОК ФОРМАТИРОВАНИЯ {glossary} ---
        formatted_data = None
        glossary_content = "" 

        if full_context_glossary and combined_text:
            formatted_data, filtered_terms_count = self.context_manager.format_glossary_for_ai_generation(
                full_context_glossary=full_context_glossary,
                text_content=combined_text,
                include_notes=include_notes,
                settings=settings
            )
            log_info['used_for_context'] = filtered_terms_count
            
            if formatted_data:
                if include_notes:
                    glossary_content = f"```json\n{formatted_data}\n```"
                else:
                    glossary_content = formatted_data
        
        # --- 3. БЛОК ФОРМАТИРОВАНИЯ {mode} ---
        DEFAULT_HEADER = "" # (сокращено для краткости кода)
        
        # Загружаем сырые данные из конфига
        prompts_config = api_config.internal_prompts()
        
        mode_instruction_raw = []
        if not settings.get('glossary_is_paired', False):
            if include_notes:
                if is_supplement:
                    mode_instruction_raw = prompts_config.get('glossary_context_simple', DEFAULT_HEADER)
                else:
                    mode_instruction_raw = prompts_config.get('glossary_context_full_update_mode', DEFAULT_HEADER)
            else:
                mode_instruction_raw = prompts_config.get('glossary_context_simple', DEFAULT_HEADER)

        mode_content = "\n".join(mode_instruction_raw) if isinstance(mode_instruction_raw, list) else str(mode_instruction_raw)
        
        # --- 4. БЛОК ДИНАМИЧЕСКИХ ПРИМЕРОВ {examples} ---
        # Загружаем базу примеров
        examples_db = prompts_config.get('glossary_output_examples', {})
        
        # Paired extraction must copy the published RU wording; generic synthetic
        # examples can suggest translations or grammar not present in this book.
        selected_examples_list = (
            [] if settings.get('glossary_is_paired', False)
            else list(examples_db.get('base', []))
        )
        
        # Детекция языка (берем срез текста)
        sample_text = combined_text[:5000]
        
        # Флаг: нашли ли мы какой-то специфический язык?
        found_specific_lang = False
        
        # Китайский (CJK Unified Ideographs)
        if not settings.get('glossary_is_paired', False) and re.search(r'[\u4e00-\u9fff]', sample_text):
            selected_examples_list.extend(examples_db.get('zh', []))
            found_specific_lang = True
            
        # Корейский (Hangul Syllables)
        if not settings.get('glossary_is_paired', False) and re.search(r'[\uac00-\ud7af]', sample_text):
            selected_examples_list.extend(examples_db.get('ko', []))
            found_specific_lang = True
            
        # Японский (Hiragana / Katakana)
        if not settings.get('glossary_is_paired', False) and re.search(r'[\u3040-\u309f\u30a0-\u30ff]', sample_text):
            selected_examples_list.extend(examples_db.get('jp', []))
            found_specific_lang = True

        # Если не нашли ни китайского, ни корейского, ни японского — добавляем en
        if not settings.get('glossary_is_paired', False) and not found_specific_lang:
            selected_examples_list.extend(examples_db.get('en', []))

        examples_content = (
            '' if settings.get('glossary_is_paired', False)
            else "```json\n{\n" + ",\n".join(selected_examples_list) + "\n}\n```"
        )

        # --- 5. СБОРКА ФИНАЛЬНОГО ПРОМПТА ---
        prompt = safe_format(
            prompt_template, 
            mode=mode_content,      
            glossary=glossary_content, 
            text=(
                f'{text_placeholder[0]}{combined_text}{text_placeholder[1]}'
                if text_placeholder else combined_text
            ),
            examples=examples_content # <-- Вставляем динамические примеры
        )

        # --- Системная инструкция ---
        if self.use_system_instruction:
            self.system_instruction = settings.get('system_instruction')
        else:
            self.system_instruction = None

        debug_report = "Промпт для пакетной генерации (Smart Examples v1)."
        return prompt, self.system_instruction, debug_report, log_info, full_context_glossary
    
    
    def prepare_batch_for_api(self, epub_path, chapter_list, system_instruction_text):
        original_contents = {}
        # Собираем весь СЫРОЙ текст пакета в одну строку
        full_raw_text_for_glossary_filter = ""
        with zipfile.ZipFile(epub_path, "r") as epub_zip:
            for chapter_path in chapter_list:
                content = epub_zip.read(chapter_path).decode("utf-8", "ignore")
                original_contents[chapter_path] = content
                full_raw_text_for_glossary_filter += content + "\n"

        # --- Этап 1: Фильтруем глоссарий ОДИН РАЗ на основе всего СЫРОГО текста ---
        # Sequential-прогон: только точные вхождения в главу. Добор вложенных
        # подстрок засоряет промпт чужими терминами (~400 из 1009 вместо ~100).
        saved_threshold = getattr(self.context_manager, "fuzzy_threshold", None)
        saved_strict = getattr(self.context_manager, "strict_glossary", None)
        if self.sequential_mode:
            self.context_manager.strict_glossary = True
        try:
            glossary_string = self.context_manager.format_glossary_for_prompt(
                text_content=full_raw_text_for_glossary_filter,
                current_chapters_list=chapter_list # <--- ПЕРЕДАЕМ
            )
        finally:
            if self.sequential_mode:
                if saved_threshold is not None:
                    self.context_manager.fuzzy_threshold = saved_threshold
                self.context_manager.strict_glossary = bool(saved_strict)

        # --- Этап 2: В цикле СЕГМЕНТИРУЕМ каждую главу отдельно ---
        combined_content_for_ai = []
        for i, chapter_path in enumerate(chapter_list):
            original_chapter_content = original_contents[chapter_path]

            # Сегментируем ОДНУ главу
            segmented_chapter_content = self.context_manager.prepare_html_for_translation(original_chapter_content)
            
            # Извлекаем <body> из СЕГМЕНТИРОВАННОЙ главы
            content_to_add = process_body_tag(segmented_chapter_content, return_parts=False, body_content_only=False)
            
            content_with_placeholders = self._replace_media_with_placeholders(content_to_add)
            prettified_content = "\n" + prettify_html_for_ai(content_with_placeholders) + "\n"
            
            combined_content_for_ai.append(self.BOUNDARY_MARKER.format(chapter_id=i))
            combined_content_for_ai.append(prettified_content)
        
        combined_content_for_ai.append(self.BOUNDARY_MARKER.format(chapter_id=len(chapter_list)))
        
        # --- Этап 3: Собираем финальный промпт из СЕГМЕНТИРОВАННЫХ частей и ОТФИЛЬТРОВАННОГО глоссария ---
        full_text_for_api = "\n".join(combined_content_for_ai)
        
        # Загружаем шаблон и форматируем его
        # ДЕФОЛТНАЯ СТРОКА НА СЛУЧАЙ ОШИБКИ КОНФИГА
        DEFAULT_BATCH_INSTR = (
            "\n\n### ИНСТРУКЦИЯ ПО ПАКЕТНОЙ ОБРАБОТКЕ\n"
            "Требуется обработать каждый документ ниже и **ПОЛНОСТЬЮ И В ТОЧНОСТИ СОХРАНИТЬ** эти разделительные маркеры с их номерами в итоговом ответе.\n\n"
            "*   Начало первого документа:\n```html\n{full_text_for_api}\n```\n*   Конец последнего документа.\n\n"
        )
        
        template = api_config.internal_prompts().get('batch_instruction', DEFAULT_BATCH_INSTR)

        final_text_for_api = safe_format(template, full_text_for_api=full_text_for_api)

        previous_reference = self._build_previous_chapter_reference(chapter_list)
        user_prompt, _, debug_report = self._build_with_placeholders(
            final_text_for_api,
            glossary_string,
            system_instruction_text,
            batch_mode=True,
            previous_chapter_reference=previous_reference,
        )
        return user_prompt, self.system_instruction, debug_report, original_contents

    def prepare_json_for_api(self, document_model, raw_source_text, system_instruction_text, current_chapters_list=None):
        glossary_string = self.context_manager.format_glossary_for_prompt(
            text_content=raw_source_text,
            current_chapters_list=current_chapters_list
        )
        source_payload = build_translation_payload(document_model)
        transport_payload = build_transport_payload(source_payload)
        payload_text = json.dumps(transport_payload, ensure_ascii=False, indent=2)
        base_text_for_api = f"\n```json\n{payload_text}\n```\n"
        previous_reference = self._build_previous_chapter_reference(current_chapters_list)
        user_prompt, _, debug_report = self._build_with_placeholders(
            base_text_for_api,
            glossary_string,
            system_instruction_text,
            previous_chapter_reference=previous_reference,
        )
        debug_report = f"{debug_report}\nTRANSPORT: JSON"
        return f"{user_prompt}\n\n{self.JSON_CONTRACT}", self.system_instruction, debug_report, source_payload

    def prepare_json_batch_for_api(self, documents_payload, raw_source_text, system_instruction_text, current_chapters_list=None):
        glossary_string = self.context_manager.format_glossary_for_prompt(
            text_content=raw_source_text,
            current_chapters_list=current_chapters_list
        )
        payload = build_batch_translation_payload(documents_payload)
        payload_text = json.dumps(payload, ensure_ascii=False, indent=2)
        base_text_for_api = f"\n```json\n{payload_text}\n```\n"
        previous_reference = self._build_previous_chapter_reference(current_chapters_list)
        user_prompt, _, debug_report = self._build_with_placeholders(
            base_text_for_api,
            glossary_string,
            system_instruction_text,
            batch_mode=True,
            previous_chapter_reference=previous_reference,
        )
        debug_report = f"{debug_report}\nTRANSPORT: JSON_BATCH"
        return f"{user_prompt}\n\n{self.JSON_BATCH_CONTRACT}", self.system_instruction, debug_report, payload
        
    def prepare_for_api(self, text_content, system_instruction_text, completion_data=None, current_chapters_list=None):
        """
        Готовит промпт. Версия 3.0: Корректно поддерживает режим завершения,
        сохраняя оригинальный промпт.
        """
        # --- НАЧАЛО НОВОЙ ЛОГИКИ: КОНТЕКСТ ДЛЯ ГЛОССАРИЯ ---
        # В режиме завершения глоссарий всегда фильтруется по ПОЛНОМУ ОРИГИНАЛУ,
        # который мы передаем в completion_data.
        # В обычном режиме `text_content` и есть оригинал.
        original_text_for_glossary = completion_data['original_content'] if completion_data else text_content
        # Sequential: глоссарий только по точным вхождениям (без fuzzy/подстрок),
        # иначе в промпт уходит ~400 чужих терминов вместо ~100 по главе.
        saved_strict = getattr(self.context_manager, "strict_glossary", None)
        if self.sequential_mode:
            self.context_manager.strict_glossary = True
        try:
            glossary_string = self.context_manager.format_glossary_for_prompt(
                text_content=original_text_for_glossary,
                current_chapters_list=current_chapters_list # <--- ПЕРЕДАЕМ
            )
        finally:
            if self.sequential_mode:
                self.context_manager.strict_glossary = bool(saved_strict)
        # --- КОНЕЦ НОВОЙ ЛОГИКИ ---

        # Готовим основной текст для перевода, как и раньше
        segmented_text_for_ai = self.context_manager.prepare_html_for_translation(text_content)
        text_content_with_placeholders = self._replace_media_with_placeholders(segmented_text_for_ai)
        prettified_content = prettify_html_for_ai(text_content_with_placeholders)

        # --- Собираем ОСНОВНУЮ часть промпта ---
        # Эта часть будет одинаковой и для первого, и для второго запуска
        base_text_for_api = f"\n```html\n{prettified_content}\n```\n"
        previous_reference = self._build_previous_chapter_reference(current_chapters_list)
        user_prompt_base, _, _ = self._build_with_placeholders(
            base_text_for_api,
            glossary_string,
            system_instruction_text,
            previous_chapter_reference=previous_reference,
        )

        # --- Если это задача на завершение, ДОБАВЛЯЕМ "ХВОСТ" ---
        if completion_data:
            partial_translation = completion_data.get('partial_translation', '')
            
            DEFAULT_COMPLETION_INSTR = (
                "\n---\n"
                "### ЗАДАЧА: ДОПЕРЕВОД ПРЕРВАННОГО ОТВЕТА ###\n"
                "Верни только недостающую часть перевода.\n"
                "Не повторяй уже переведенный фрагмент и не начинай заново с начала чанка.\n"
                "Продолжай с первого незавершенного безопасного места, сохраняя HTML-структуру, теги и служебные маркеры.\n"
                "Если последний фрагмент оборван внутри предложения или блока, начни с ближайшего естественного продолжения, не дублируя хвост.\n"
                "\n--- УЖЕ ПЕРЕВЕДЕНО:\n"
                "```html\n"
                "{partial_translation}\n"
                "```\n"
                "---\n"
                "Верни только продолжение, без пояснений и без повтора уже готового текста.\n"
            )
            
            # Загружаем шаблон целиком (вместе с заголовком 'ПРЕРВАННЫЙ ОТВЕТ' и плейсхолдером)
            completion_template = api_config.internal_prompts().get('completion_instruction', DEFAULT_COMPLETION_INSTR)
            
            # Форматируем шаблон, вставляя частичный перевод
            completion_block = safe_format(completion_template, partial_translation=partial_translation)

            final_user_prompt = user_prompt_base + completion_block
            
            # Системная инструкция уже встроена в user_prompt_base через _build_with_placeholders
            return final_user_prompt, self.system_instruction, "Промпт для завершения перевода"
        else:
            # Если это обычная задача, возвращаем базовый промпт
            return user_prompt_base, self.system_instruction, "Стандартный промпт"
        
    def _build_with_placeholders(
        self,
        text_for_api,
        glossary_string,
        system_instruction_text,
        batch_mode=False,
        previous_chapter_reference=None,
    ):
        """
        Собирает промпт. Версия с прямой поддержкой системных инструкций.
        """
        # --- НОВАЯ УНИВЕРСАЛЬНАЯ ЛОГИКА ---
        # 1. Определяем, какой будет системная инструкция
        self.system_instruction = system_instruction_text if self.use_system_instruction else None

        # 1.1 СБОРКА ДИНАМИЧЕСКИХ ПРИМЕРОВ ФОРМАТИРОВАНИЯ
        # Загружаем базу примеров
        prompts_config = api_config.internal_prompts()
        examples_db = prompts_config.get('translation_output_examples', {})
        
        # Очищаем HTML перед анализом (используем get_text, как указано в требовании)
        # Берем срез, чтобы не анализировать слишком большие объемы
        sample_text = BeautifulSoup(text_for_api, 'html.parser')
        sample_text = sample_text.get_text()[:4000]
        
        # Считаем вес каждого языка (количество символов)
        # Английский теперь тоже участвует в конкуренции
        lang_counts = {
            'zh': len(re.findall(r'[\u4e00-\u9fff]', sample_text)), # Chinese
            'ko': len(re.findall(r'[\uac00-\ud7af]', sample_text)), # Korean
            'jp': len(re.findall(r'[\u3040-\u309f\u30a0-\u30ff]', sample_text)), # Japanese
            'en': len(re.findall(r'[a-zA-Z]', sample_text))        # English
        }
        
        # Находим язык с максимальным вхождением
        most_frequent_lang = max(lang_counts, key=lang_counts.get)
        
        # Если символов языков > 0, используем победителя, иначе по умолчанию 'en'
        target_key = most_frequent_lang if lang_counts[most_frequent_lang] > 0 else 'en'
        
        # Строгая цепочка фолбека: Целевой язык -> en -> base -> пустой список
        if target_key in examples_db:
            selected_examples_list = list(examples_db[target_key])
        elif 'en' in examples_db:
            selected_examples_list = list(examples_db['en'])
        elif 'base' in examples_db:
            selected_examples_list = list(examples_db['base'])
        else:
            selected_examples_list = []
            
        examples_content = "\n".join(selected_examples_list) if isinstance(selected_examples_list, list) else str(selected_examples_list)

        # 2. Формируем пользовательский промпт, который теперь НИЧЕГО не знает о системных инструкциях.
        #    Он просто заполняет шаблон основного промпта.
        effective_prompt = self._effective_translation_prompt()
        user_prompt = safe_format(
            effective_prompt,
            text=text_for_api,
            glossary=glossary_string if glossary_string and "Глоссарий пуст" not in glossary_string else "",
            format_examples=examples_content, # <-- Вставляем динамические примеры
            previous_chapter_reference=previous_chapter_reference or "",
        )
        
        # 3. Собираем отчет (без изменений)
        
        token_estimator = TokenCounter()
        report_lines = ["--- ОТЧЕТ О СТРУКТУРЕ ПРОМПТА (v3 - Dynamic Examples) ---"]
        if self.system_instruction:
            report_lines.append("РЕЖИМ: Системные инструкции")
            est_sys_tokens = token_estimator.estimate_tokens(self.system_instruction)
            report_lines.append(f"Системная инструкция: ~{est_sys_tokens:,} токенов")
        else:
            report_lines.append("РЕЖИМ: Классический (весь промпт в одном запросе)")
    
        est_user_tokens = token_estimator.estimate_tokens(user_prompt)
        report_lines.append(f"Пользовательский контент: ~{est_user_tokens:,} токенов")
        if self.sequential_mode:
            reference_tokens = token_estimator.estimate_tokens(previous_chapter_reference or "")
            report_lines.append(f"SEQUENTIAL REFERENCE: ~{reference_tokens:,} tokens")
        report_lines.append(f"ИТОГО НА ВХОД: ~{(est_sys_tokens if self.system_instruction else 0) + est_user_tokens:,} токенов")
        
        debug_report = "\n".join(report_lines)
        return user_prompt, self.system_instruction, debug_report


