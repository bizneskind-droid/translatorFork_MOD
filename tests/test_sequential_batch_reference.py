"""Проверка: пачка внутри цепочки получает опору на уже переведённую предыдущую главу."""
import json
import sys

from gemini_translator.core.worker_helpers.prompt_builder import PromptBuilder

MASTER = "/home/almaz/projects/path-of-wizard/Путь_Волшебника.epub"
# Без этой переменной _load_master_epub_reference молчит, и тест, который
# опирается на мастер, проверяет не цепочку, а пустоту.
import os as _os
_os.environ.setdefault("TRANSLATOR_SEQUENTIAL_MASTER_EPUB", MASTER)
_os.environ.setdefault("TRANSLATOR_SEQUENTIAL_MASTER_PREFIX", "EPUB/")
O = ["EPUB/chapter_00223.xhtml", "EPUB/chapter_00224.xhtml", "EPUB/chapter_00225.xhtml"]


class PM:
    project_folder = "/tmp/bp_dbg/prj"

    def get_versions_for_original(self, p):
        return {}


class CM:
    def format_glossary_for_prompt(self, **kw):
        return "g"


def ref_of(builder, chapters):
    # Строим реальный промпт пачки; жёсткий отказ движка возвращаем маркером —
    # тест ждёт REFUSED там, где опоры быть не должно.
    try:
        prompt, _, _, _ = builder.prepare_json_batch_for_api(
            [{"id": c} for c in chapters], "текст", None, chapters
        )
    except Exception as exc:  # noqa: BLE001 — SequentialReferenceMissing и обёртки
        return f"REFUSED {type(exc).__name__}: {exc}"[:120]
    i = prompt.find("<previous_chapter_reference>")
    if i < 0:
        return "REFUSED no-placeholder"
    return prompt[i + 27:i + 90].replace("\n", " ").strip()


def mk(starts, chain_len=3):
    return PromptBuilder(
        "", CM(), False, sequential_mode=True, project_manager=PM(),
        provider_file_suffix="_translated_agy",
        sequential_chapter_order=O[:chain_len], sequential_chain_starts=starts,
    )


fails = []


def expect(name, got, must_contain, must_not=None):
    ok = must_contain in got and (must_not is None or must_not not in got)
    print(f"{'OK ' if ok else 'FAIL'} {name}: {got[:60]}")
    if not ok:
        fails.append(name)


# 1. Старт цепочки объявлен на 224, хотя книжная цепочка начинается с 223:
#    это потеря опоры, а не начало книги → отказ (инцидент с главой 300).
expect("одиночно старт 224 — старт не в начале книги", ref_of(mk([O[1]]), [O[1]]),
       "REFUSED SequentialReferenceMissing")
# 2. Одиночная задача не-старт: опора = предыдущая глава.
expect("одиночно 225", ref_of(mk([O[0]]), [O[2]]), "Глава 224")
# 3. Пачка [224,225]: первая глава пачки — не начало книги, цепочку ведём с 223.
expect("пачка 224-225", ref_of(mk([O[0]]), [O[1], O[2]]), "Глава 223")
# 4. Пачка, начинающаяся со старта цепочки: опоры нет (её и неоткуда взять).
expect("пачка со старта 223-224", ref_of(mk([O[0]]), [O[0], O[1]]), "NO PREVIOUS TRANSLATED")
# 5. Глава внутри цепочки, но опоры физически нет (мастер-EPUB пуст) → жёсткий отказ.
b_empty = mk([O[0]])
b_empty._load_master_epub_reference = lambda previous_chapter_path: ""
expect("ссылка пустая = отказ", ref_of(b_empty, [O[2]]), "REFUSED")



# --- глоссарий: оба формата реестра ---
import json as _json
import tempfile
from pathlib import Path as _Path
from gemini_translator.cli import _merge_into_authoritative

_tmp = _Path(tempfile.mkdtemp())


def merge_case(name, payload, new_terms, expect_type):
    f = _tmp / f"{name}.json"
    f.write_text(_json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    _merge_into_authoritative(str(f), new_terms)
    data = _json.loads(f.read_text(encoding="utf-8"))
    ok = isinstance(data, expect_type) and "测试新词" in (data if isinstance(data, dict) else
        {e.get("original"): e for e in data})
    print(f"{'OK ' if ok else 'FAIL'} глоссарий {name}: формат {type(data).__name__}, записей {len(data)}")
    if not ok:
        fails.append(f"глоссарий {name}")


merge_case("dict", {"杜克": {"key": "杜克", "rus": "Дук", "note": "Персонаж"}},
           [{"original": "测试新词", "rus": "тест"}], dict)
merge_case("list", [{"original": "杜克", "rus": "Дук"}],
           [{"original": "测试新词", "rus": "тест"}], list)
print("ИТОГ глоссария:", "все проверки прошли" if not [f for f in fails if f.startswith("глоссарий")] else "провал")

print("\nИТОГ:", "все проверки прошли" if not fails else f"провалено: {fails}")
sys.exit(1 if fails else 0)