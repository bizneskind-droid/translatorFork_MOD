"""Read parallel EPUB chapters for the glossary generator, without repacking either book."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from zipfile import ZipFile

from bs4 import BeautifulSoup

try:
    import pymorphy3
except ImportError:  # pragma: no cover - project dependency is present in normal runs
    pymorphy3 = None


_RU_WORD_RE = re.compile(r'[А-Яа-яЁё]+(?:[-ʼ’\'][А-Яа-яЁё]+)*')
_MORPH = None


@lru_cache(maxsize=256)
def _russian_lemmas(text: str) -> tuple[str, ...]:
    """Return Russian word lemmas while keeping the original word order."""
    global _MORPH
    words = _RU_WORD_RE.findall(text or '')
    if not words:
        return ()
    if pymorphy3 is None:
        return tuple(word.lower().replace('ё', 'е') for word in words)
    if _MORPH is None:
        _MORPH = pymorphy3.MorphAnalyzer(lang='ru')
    result = []
    for word in words:
        try:
            parsed = _MORPH.parse(word)[0]
            result.append(parsed.normal_form.lower().replace('ё', 'е'))
        except Exception:
            result.append(word.lower().replace('ё', 'е'))
    return tuple(result)


def _contains_russian_form(text: str, candidate: str) -> bool:
    """Match a canonical Russian form against an inflected form in the text."""
    words = _RU_WORD_RE.findall(candidate or '')
    if not words:
        return False
    if pymorphy3 is not None:
        global _MORPH
        if _MORPH is None:
            _MORPH = pymorphy3.MorphAnalyzer(lang='ru')
        try:
            first_word_parses = _MORPH.parse(words[0])
            case_parses = [p for p in first_word_parses
                           if getattr(p, 'is_known', True) and getattr(p.tag, 'case', None)]
            # If the leading word is in the dictionary and has case forms,
            # require a nominative reading. Unknown/fantasy proper names
            # (is_known=False) remain eligible; lexical evidence is still checked below.
            if case_parses and not any(p.tag.case == 'nomn' for p in case_parses):
                return False
        except Exception:
            pass
    if candidate in text:
        return True
    wanted = _russian_lemmas(candidate)
    haystack = _russian_lemmas(text)
    if not wanted or len(wanted) > len(haystack):
        return False
    width = len(wanted)
    return any(haystack[i:i + width] == wanted
               for i in range(len(haystack) - width + 1))


@dataclass(frozen=True)
class ChapterPair:
    number: int
    source: str
    translation: str

    def render(self) -> str:
        return f'ГЛАВА {self.number}\n原文\n{self.source}\n已有机翻 (RU)\n{self.translation}'

    def contains(self, key: str, rus: str) -> bool:
        return bool(key.strip() and rus.strip() and key in self.source
                    and _contains_russian_form(self.translation, rus))


def _body(archive, name):
    soup = BeautifulSoup(archive.read(name).decode('utf-8-sig'), 'html.parser')
    body = soup.body or soup
    # Preserve inline spans (e.g. 杜<em>克</em>), but never join adjacent paragraphs.
    for tag in body.find_all(['p', 'div', 'li', 'blockquote', 'section', 'br',
                              'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'td', 'th']):
        tag.insert_before('\n')
        tag.insert_after('\n')
    lines = (' '.join(line.split()) for line in body.get_text().splitlines())
    return '\n'.join(line for line in lines if line)


def _number(name):
    match = re.fullmatch(r'(?:(?:chapter|chap|ch)[_ .-]?)?(\d+)', Path(name).stem, re.I)
    return int(match[1]) if match else None


def numbered_chapters(names):
    """Exclude cover, volume and navigation pages before offset/limit."""
    return [name for name in names if _number(name) is not None]


def _index(names):
    result = {}
    for name in names:
        number = _number(name)
        if number is None:
            continue
        if number in result:
            raise ValueError(f'Неоднозначный номер главы {number}: {result[number]}, {name}')
        result[number] = name
    return result


def read_pairs(source, translation, members):
    # The task manager can replace the source path with a virtual mem:// path.
    with open(source, 'rb') as src, open(translation, 'rb') as dst, ZipFile(src) as left, ZipFile(dst) as right:
        for name, translated_name in members.items():
            yield name, ChapterPair(_number(name), _body(left, name), _body(right, translated_name))


@dataclass
class PairPlan:
    translation: str
    members: dict[str, str]
    sizes: dict[str, int]
    skipped: list[int]

    def report(self):
        numbers = [_number(name) for name in self.members]
        return {'translation_epub': self.translation, 'chapters': len(numbers),
                'range': f'{min(numbers)}-{max(numbers)}' if numbers else None,
                'skipped_no_translation': self.skipped, 'pair_chars': sum(self.sizes.values())}


def prepare_pairs(source, chapters, translation, translated_chapters):
    if Path(source).samefile(translation):
        raise ValueError('Оригинал и перевод должны быть разными файлами')
    left, right = _index(chapters), _index(translated_chapters)
    members = {name: right[n] for n, name in left.items() if n in right}
    sizes = {}
    for name, pair in read_pairs(source, translation, members):
        if pair.source and re.search('[а-яА-ЯёЁ]', pair.translation):
            sizes[name] = len(pair.render())
    return PairPlan(translation, {k: members[k] for k in sizes}, sizes,
                    [n for n, name in left.items() if name not in sizes])


def translation_prompt(base=None, admission=None, task=None):
    config = Path(__file__).resolve().parents[1] / 'config'
    files = [base or config / 'default_glossary_prompt.txt']
    if admission is not False:
        files.append(admission or config / 'glossary_admission_threshold.txt')
    files.append(task or config / 'glossary_from_translation.txt')
    blocks = [Path(path).expanduser().read_text(encoding='utf-8').rstrip() for path in files]
    if not all(blocks) or '{text}' not in blocks[0]:
        raise ValueError('Пустой блок промпта или отсутствует {text}')
    return '\n\n'.join(blocks) + '\n'
