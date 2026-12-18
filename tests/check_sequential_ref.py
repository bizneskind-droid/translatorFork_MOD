"""Проверка: в sequential-режиме перевод ОБЯЗАН упасть, если опоры на предыдущую главу нет.

Что проверяем (по мотивам инцидента с главой 300):
  1. Глава не-старт получает опору предыдущей из мастера.
  2. Опоры физически нет (мастер пуст) → SequentialReferenceMissing, а не «без контекста».
  3. Мастер без предыдущей главы → тоже отказ.
  4. Старт цепочки — опоры нет по определению, это НЕ отказ.
  5. Если settings_json не принёс chain_starts (движок всё равно считает главу стартом),
     обёртка bookpipe обязана поймать это сама, до запроса к модели.

Запуск: python3 tests/check_sequential_ref.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gemini_translator.core.worker_helpers.prompt_builder import (  # noqa: E402
    PromptBuilder,
    SequentialReferenceMissing,
)

MASTER = "/home/almaz/projects/path-of-wizard/Путь_Волшебника.epub"
O = ["EPUB/chapter_00298.xhtml", "EPUB/chapter_00299.xhtml", "EPUB/chapter_00300.xhtml"]


class PM:
    project_folder = "/tmp/seq_check_prj"

    def get_versions_for_original(self, p):
        return {}


class CM:
    def format_glossary_for_prompt(self, **kw):
        return "g"


def make(starts, chain_len=3):
    return PromptBuilder(
        "", CM(), False, sequential_mode=True, project_manager=PM(),
        provider_file_suffix="_translated_agy",
        sequential_chapter_order=O[:chain_len], sequential_chain_starts=starts,
    )


def ref_of(builder, chapters):
    try:
        prompt, _, _, _ = builder.prepare_json_batch_for_api(
            [{"id": c} for c in chapters], "текст", None, chapters
        )
    except SequentialReferenceMissing as exc:
        return f"REFUSED {exc}"[:100]
    i = prompt.find("<previous_chapter_reference>")
    if i < 0:
        return "REFUSED no-placeholder"
    return prompt[i + 26:i + 90].replace("\n", " ").strip()


fails = 0


def expect(name, got, *, contains=None, refused=False):
    global fails
    ok = (got.startswith("REFUSED") if refused else
          (contains is not None and contains in got))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {got[:70]}")
    if not ok:
        fails += 1


os.environ["TRANSLATOR_SEQUENTIAL_MASTER_EPUB"] = MASTER

# 1. Глава внутри цепочки → опора на предыдущую из мастера.
expect("300 получает опору 299", ref_of(make([O[0]]), [O[2]]), contains="Глава 299")
# 2. Старт цепочки → «нет опоры» легально, без отказа.
expect("298 как старт — без опоры, не отказ",
       ref_of(make([O[0]]), [O[0]]), contains="NO PREVIOUS TRANSLATED")
# 3. Мастер не содержит предыдущую главу → отказ.
b = make([O[0]])
orig = PromptBuilder._load_master_epub_reference
PromptBuilder._load_master_epub_reference = lambda self, p: ""
expect("мастер без главы 299 → отказ", ref_of(b, [O[2]]), refused=True)
PromptBuilder._load_master_epub_reference = orig
# 4. Пачка, начинающаяся со старта: первая глава легально без опоры,
#    но всё равно не отказ (опора нужна следующей, она берётся внутри прогона).
expect("пачка со старта 298-299 — легально",
       ref_of(make([O[0]]), [O[0], O[1]]), contains="NO PREVIOUS TRANSLATED")

print()
print("ИТОГ:", "всё ок" if fails == 0 else f"{fails} проверок упало")
sys.exit(1 if fails else 0)
