"""
English / Arabic text for the whole app.

The English text itself is the key: `t("Save")` gives "Save" in English and
"حفظ" in Arabic. Text with values in it uses named placeholders:

    t("Welcome, {name}", name=user['full_name'])

The Arabic translations live in src/locales/ar.json (English -> Arabic). A
sentence missing from that file shows in English instead of breaking the page.

Messages that come from the services (errors, results) are plain English
sentences, often with values in them ("Student 'S001' not found"). `t()`
translates them too: it matches them against the dictionary's templates,
and translates the values it finds where they are known words.

Which language: the page sets a provider (`set_language_provider`) that reads
the signed-in user's choice; anything without a page (the scheduler) uses
English.
"""

from __future__ import annotations

import json
import re
import string
import threading
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ENGLISH = "en"
ARABIC = "ar"
LANGUAGES = {ENGLISH: "English", ARABIC: "العربية"}
RTL_LANGUAGES = {ARABIC}

LOCALES_DIR = Path(__file__).resolve().parent.parent / "locales"

_language_provider: Optional[Callable[[], str]] = None
_fixed = threading.local()   # use_language(): one language for a piece of work


def set_language_provider(provider: Optional[Callable[[], str]]) -> None:
    """Tell the app where the current language comes from (the page's session state)."""
    global _language_provider
    _language_provider = provider


@contextmanager
def use_language(lang: Optional[str]):
    """
    Run a piece of work in `lang` whatever the page says (a PDF built after
    the click, outside the page run). None keeps the current language.
    """
    before = getattr(_fixed, "lang", None)
    _fixed.lang = lang if lang in LANGUAGES else before
    try:
        yield
    finally:
        _fixed.lang = before


def current_language() -> str:
    fixed = getattr(_fixed, "lang", None)
    if fixed is not None:
        return fixed
    if _language_provider is None:
        return ENGLISH
    try:
        lang = _language_provider()
    except Exception:
        return ENGLISH
    return lang if lang in LANGUAGES else ENGLISH


def is_rtl(lang: Optional[str] = None) -> bool:
    return (lang or current_language()) in RTL_LANGUAGES


@lru_cache(maxsize=None)
def _catalog(lang: str) -> Dict[str, str]:
    """English -> translation for `lang` (empty for English)."""
    if lang == ENGLISH:
        return {}
    path = LOCALES_DIR / f"{lang}.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if isinstance(v, str) and v}


_FIELD = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?:![rsa])?(?::[^{}]*)?\}")


@lru_cache(maxsize=None)
def _templates(lang: str) -> List[Tuple[Tuple[re.Pattern, re.Pattern], str, Tuple[str, ...]]]:
    """
    The dictionary entries with placeholders, as patterns that match a
    finished English sentence: "Student {student_id} not found" matches
    "Student S001 not found" and gives student_id="S001". Each template has
    a short-values and a long-values pattern ("Marked {student} {status}"
    on "Marked Ali (2021001) present": the second one gives status="present").
    """
    out = []
    for english, translated in _catalog(lang).items():
        if "{" not in english:
            continue
        names: List[str] = []
        lazy = greedy = ""
        pos = 0
        for m in _FIELD.finditer(english):
            fixed_text = re.escape(english[pos:m.start()].replace("{{", "{").replace("}}", "}"))
            lazy += fixed_text
            greedy += fixed_text
            name = m.group(1)
            if name in names:          # the same value twice: match it once, then the same text again
                lazy += f"(?P={name})"
                greedy += f"(?P={name})"
            else:
                names.append(name)
                lazy += f"(?P<{name}>.+?)"
                greedy += f"(?P<{name}>.+)"
            pos = m.end()
        tail = re.escape(english[pos:].replace("{{", "{").replace("}}", "}"))
        if not names:
            continue
        try:
            compiled = (re.compile(f"^{lazy}{tail}$", re.DOTALL), re.compile(f"^{greedy}{tail}$", re.DOTALL))
        except re.error:
            continue
        # Longer fixed text first: the most specific template wins
        fixed = len(_FIELD.sub("", english))
        out.append((fixed, compiled, translated, tuple(names)))
    out.sort(key=lambda item: -item[0])
    return [(compiled, translated, names) for _, compiled, translated, names in out]


def _plain_format(template: str, values: Dict[str, Any]) -> str:
    """str.format, but a bad or missing value never breaks the page."""
    try:
        return template.format(**values)
    except (KeyError, IndexError, ValueError, AttributeError):
        return string.Formatter().vformat(template, (), _SafeDict(values))


class _SafeDict(dict):
    def __missing__(self, key):
        return "{" + key + "}"


def translate_message(message: Any, lang: Optional[str] = None) -> str:
    """
    A finished English sentence (often from a service) in the current
    language: an exact dictionary entry, else a template with values.
    """
    text = str(message)
    lang = lang or current_language()
    if lang == ENGLISH or not text:
        return text
    return _translate_cached(text, lang)


@lru_cache(maxsize=4096)
def _translate_cached(text: str, lang: str) -> str:
    """translate_message without the checks; the camera page repeats the same messages many times a second."""
    catalog = _catalog(lang)
    exact = catalog.get(text)
    if exact is not None:
        return exact
    # Keep a leading emoji / mark and the outer spaces apart from the sentence
    stripped = text.strip()
    if stripped != text and stripped:
        inner = translate_message(stripped, lang)
        if inner != stripped:
            start = text.index(stripped)
            return text[:start] + inner + text[start + len(stripped):]
    # Several sentences: each one on its own first, so a template that
    # starts with a value does not swallow the sentence before it
    parts = _SENTENCES.split(text)
    split_result = None
    if len(parts) > 1:
        translated_parts = [translate_message(p, lang) if p.strip() else p for p in parts]
        if all(new != old for new, old in zip(translated_parts, parts) if old.strip()):
            return "".join(translated_parts)
        if translated_parts != parts:
            split_result = "".join(translated_parts)
    for (lazy, greedy), translated, names in _templates(lang):
        m = lazy.match(text)
        if m:
            best = m
            other = greedy.match(text)
            if other and other.groupdict() != m.groupdict():
                # The split whose values are known words ('present', 'Admin') reads best
                known = lambda match: sum(match.group(n) in catalog for n in names)
                if known(other) > known(m):
                    best = other
            values = {name: _translate_value(best.group(name), lang) for name in names}
            return _plain_format(_strip_specs(translated), values)
    return split_result if split_result is not None else text


_SENTENCES = re.compile(r"(?<=[.!?:;])(\s+)")
_SPEC = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?:![rsa])?(?::[^{}]*)?\}")


def _strip_specs(template: str) -> str:
    """'{n:,}' -> '{n}': matched values are already formatted text."""
    return _SPEC.sub(lambda m: "{" + m.group(1) + "}", template)


def _translate_value(value: str, lang: str) -> str:
    """A value found in a message: translated when it is itself a known word ('Present', 'Admin')."""
    catalog = _catalog(lang)
    if value in catalog:
        return catalog[value]
    if len(value) > 2 and value[0] == value[-1] and value[0] in "'\"" and value[1:-1] in catalog:
        return value[0] + catalog[value[1:-1]] + value[-1]
    return value


def t(text: str, **values: Any) -> str:
    """
    `text` (English, the key) in the current language, with `values` put
    into its {placeholders}. Exceptions and whole sentences among the values
    are translated as messages ("Error: {e}" shows the service's error in
    Arabic too); names, numbers and short words are left as they are.
    """
    lang = current_language()
    if lang != ENGLISH:
        for key, value in values.items():
            if isinstance(value, BaseException) or (isinstance(value, str) and _is_sentence(value)):
                values[key] = translate_message(value, lang)
    if lang == ENGLISH:
        return _plain_format(text, values) if values else text
    translated = _catalog(lang).get(text)
    if translated is None:
        # Not in the dictionary: maybe a whole sentence from elsewhere
        if not values:
            return translate_message(text, lang)
        translated = text
    return _plain_format(translated, values) if values else translated


def _is_sentence(value: str) -> bool:
    return len(value) >= 12 and " " in value and re.search(r"[A-Za-z]{3}", value) is not None


def tv(text: str, **values: Any) -> str:
    """t(), but the values go in exactly as given (names are never translated)."""
    lang = current_language()
    template = text if lang == ENGLISH else _catalog(lang).get(text, text)
    return _plain_format(template, values) if values else template


def tc(context: str, text: str, **values: Any) -> str:
    """
    t() for a word whose translation depends on what it describes: the
    dictionary entry "student|Active" is used before plain "Active".
    English always shows `text`.
    """
    lang = current_language()
    if lang != ENGLISH:
        translated = _catalog(lang).get(f"{context}|{text}")
        if translated is not None:
            return _plain_format(translated, values) if values else translated
    return t(text, **values)


def tm(message: Any) -> str:
    """A message from a service (exception or text) in the current language."""
    return translate_message(message)


def reload_catalogs() -> None:
    """Forget the loaded dictionaries (tests, or after editing ar.json)."""
    _catalog.cache_clear()
    _templates.cache_clear()
    _translate_cached.cache_clear()


# -- dates and tables ------------------------------------------------------------

_DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
                "September", "October", "November", "December"]


def local_date(value: Any, fmt: str) -> str:
    """
    value.strftime(fmt) with day and month names in the current language
    (%A / %a / %B / %b); numbers stay 0-9.
    """
    if current_language() == ENGLISH:
        return value.strftime(fmt)
    day = _DAY_NAMES[value.weekday()]
    month = _MONTH_NAMES[value.month - 1]
    fmt = (fmt.replace("%A", "\x00A").replace("%a", "\x00a")
              .replace("%B", "\x00B").replace("%b", "\x00b"))
    text = value.strftime(fmt.replace("\x00", "%%"))
    return (text.replace("%A", t(day)).replace("%a", t(day))
                .replace("%B", t(month)).replace("%b", t(month)))


def tr_frame(frame: Any, value_columns: Tuple[str, ...] = ()) -> Any:
    """
    A pandas table for display: column names translated, and the cells of
    `value_columns` (words like 'Present') too. Call it last, just before
    st.dataframe: the code above it keeps using the English names.
    """
    if current_language() == ENGLISH:
        return frame
    frame = frame.copy()
    for column in value_columns:
        if column in frame.columns:
            frame[column] = frame[column].map(lambda v: t(v) if isinstance(v, str) and v else v)
    return frame.rename(columns=lambda c: t(c) if isinstance(c, str) and c else c)
