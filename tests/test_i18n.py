"""
English / Arabic: the dictionary, the language switch, Arabic PDF reports
and the Arabic text on the camera video.
"""

import ast
import json
import re
import types
from pathlib import Path

import numpy as np
import pytest

from src.utils import i18n
from src.utils.i18n import (
    ARABIC, ENGLISH, current_language, is_rtl, set_language_provider,
    t, tc, tm, tv, use_language,
)

ROOT = Path(__file__).resolve().parent.parent
AR = json.loads((ROOT / "src" / "locales" / "ar.json").read_text(encoding="utf-8"))

# Left in English on purpose: the developer-only liveness test page (not in
# the menu), and texts that read the same in both languages
UNTRANSLATED_FILES = {"liveness_test.py"}
SAME_IN_BOTH = {"{name}: {steps}", "XXXX-XXXX-XXXX-XXXX"}

_FIELD = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?:![rsa])?(?::[^{}]*)?\}")


@pytest.fixture
def temp_db(tmp_path):
    from src.database.schema import initialize_database
    path = tmp_path / "attendance.db"
    initialize_database(path)
    return path


@pytest.fixture
def arabic():
    set_language_provider(lambda: ARABIC)
    yield
    set_language_provider(None)


def _translated_texts():
    """Every text given to t() / tv() / tc() in the app's code."""
    files = list((ROOT / "src").rglob("*.py")) + [ROOT / "app.py"]
    for path in files:
        if path.name in UNTRANSLATED_FILES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("t", "tv", "tc"):
                args = node.args[1:] if node.func.id == "tc" else node.args
                if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
                    yield path.name, args[0].value


# -- the dictionary --------------------------------------------------------------

def test_every_text_in_the_code_has_arabic():
    missing = [(name, text) for name, text in _translated_texts()
               if text.strip() and text not in AR and text not in SAME_IN_BOTH]
    assert not missing, f"{len(missing)} texts without Arabic, e.g. {missing[:5]}"


def test_arabic_keeps_every_placeholder():
    wrong = [english for english, arabic_text in AR.items()
             if sorted(_FIELD.findall(english)) != sorted(_FIELD.findall(arabic_text))]
    assert not wrong, f"placeholders differ in: {wrong[:5]}"


def test_arabic_keeps_markdown_and_line_breaks():
    for english, arabic_text in AR.items():
        assert english.count("**") == arabic_text.count("**"), english
        assert english.count("\n") == arabic_text.count("\n"), english


# -- the language switch ---------------------------------------------------------

def test_english_is_the_default_and_unchanged():
    set_language_provider(None)
    assert current_language() == ENGLISH
    assert t("Present") == "Present"
    assert t("Welcome, {name}", name="Ali") == "Welcome, Ali"
    assert not is_rtl()


def test_arabic_switch(arabic):
    assert current_language() == ARABIC and is_rtl()
    assert t("Present") == AR["Present"]
    # Unknown text falls back to English rather than breaking the page
    assert t("A sentence nobody translated") == "A sentence nobody translated"


def test_a_bad_language_falls_back_to_english():
    set_language_provider(lambda: "xx")
    try:
        assert current_language() == ENGLISH
    finally:
        set_language_provider(None)


def test_service_messages_are_translated_with_their_values(arabic):
    message = tm("Wrong username or password. 4 tries left before the account is locked.")
    assert "4" in message and "Wrong" not in message
    changed = tm("Changed Ali Omar (5) from late to present")
    assert "Ali Omar (5)" in changed and AR["late"] in changed and AR["present"] in changed


def test_tv_never_translates_the_values(arabic):
    # 'Present' is a dictionary word, but here it is a name and stays as it is
    assert "Present" in tv("{name} - already marked", name="Present")


def test_tc_uses_the_word_for_the_context(arabic):
    assert tc("student", "Active") == AR["student|Active"]
    assert tc("nothing-for-this", "Active") == AR["Active"]


def test_use_language_overrides_and_restores():
    set_language_provider(lambda: ENGLISH)
    try:
        with use_language(ARABIC):
            assert t("Present") == AR["Present"]
        assert t("Present") == "Present"
    finally:
        set_language_provider(None)


def test_local_date_names(arabic):
    from datetime import date
    text = i18n.local_date(date(2026, 12, 7), "%A %d %B")
    assert text == f"{AR['Monday']} 07 {AR['December']}"


# -- PDF reports -----------------------------------------------------------------

def _student_stats():
    return {
        "student_id": "2021001", "name": "عبد الرحمن محمد", "department": "Computer Science",
        "is_active": True, "expected_sessions": 3, "present_count": 1, "late_count": 1,
        "absent_count": 1, "attendance_percentage": 66.7, "punctuality_percentage": 50.0,
        "history": [
            {"session_name": "Lab 1", "course_code": "TM103", "marked_at": "2026-12-01 10:00:00",
             "status": "present", "marked_by": "cv_realtime", "verified_by": None},
            {"session_name": "Lab 2", "course_code": "TM103", "marked_at": "2026-12-02 10:09:00",
             "status": "late", "marked_by": "cv_realtime", "verified_by": "manual", "left_early": True},
        ],
        "missed_sessions": [{"session_name": "Lab 3", "course_code": "TM103"}],
    }


@pytest.mark.parametrize("language", [ENGLISH, ARABIC])
def test_student_pdf_in_both_languages(language, temp_db):
    from src.services.report_service import ReportService
    pdf = ReportService(temp_db).generate_student_report_pdf(_student_stats(), language=language)
    assert pdf.startswith(b"%PDF") and len(pdf) > 1000


def test_arabic_pdf_falls_back_to_english_without_fonts(temp_db, monkeypatch):
    import src.services.report_service as report_module
    monkeypatch.setattr(report_module, "_unicode_fonts_ready", lambda: False)
    pdf = report_module.ReportService(temp_db).generate_student_report_pdf(_student_stats(), language=ARABIC)
    assert pdf.startswith(b"%PDF")


def test_pdf_language_does_not_leak_into_the_page(temp_db):
    from src.services.report_service import ReportService
    set_language_provider(lambda: ENGLISH)
    try:
        ReportService(temp_db).generate_student_report_pdf(_student_stats(), language=ARABIC)
        assert current_language() == ENGLISH
    finally:
        set_language_provider(None)


# -- camera video bar ------------------------------------------------------------

def _face(**changes):
    face = dict(reason="", is_recognized=True, student_name="Ali Omar", identity="1",
                already_marked=False, not_in_class=False, liveness_state=None, blink_count=0,
                min_blinks_required=2, challenge_type="turn_left", challenge_state="pending",
                challenge_seconds_left=7.2)
    face.update(changes)
    return types.SimpleNamespace(**face)


def test_video_bar_english_text_is_unchanged():
    from src.realtime.engine import instruction_bar
    set_language_provider(None)
    result = types.SimpleNamespace(multiple_faces=False, processed_faces=[_face()])
    text, _ = instruction_bar(result, None, 0.0)
    assert text == "Ali Omar: Blink 2 times (0/2) + Turn head LEFT  (8s)"
    one = types.SimpleNamespace(multiple_faces=False, processed_faces=[_face(min_blinks_required=1)])
    assert instruction_bar(one, None, 0.0)[0].startswith("Ali Omar: Blink 1 time (0/1)")


def test_video_bar_in_arabic(arabic):
    from src.realtime.engine import instruction_bar
    result = types.SimpleNamespace(multiple_faces=False, processed_faces=[_face()])
    text, _ = instruction_bar(result, None, 0.0)
    assert text.startswith("Ali Omar: ") and "Blink" not in text and AR["LEFT"] in text
    marked, _ = instruction_bar(result, {"time": 0.0, "name": "Ali Omar", "status": "late"}, 1.0)
    assert "Ali Omar" in marked and AR["late"] in marked


def test_arabic_text_draws_on_the_video():
    from src.realtime import text_render
    from src.realtime.engine import draw_preview
    if not text_render.available():
        pytest.skip("uharfbuzz or the fonts are not installed")
    mask = text_render.text_mask("تم التسجيل: Ali Omar (حاضر)", 24)
    assert mask.max() == 255 and mask.shape[1] > 100
    frame = np.full((240, 320, 3), 90, np.uint8)
    view = draw_preview(frame, "تم التسجيل: Ali Omar (حاضر)", (60, 180, 75), rtl=True)
    bar = view[-30:]
    assert view.shape == frame.shape and (bar == 255).any()   # white letters in the bar
