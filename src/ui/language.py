"""
The English / Arabic switch.

- The choice lives in this browser tab's session state, so every page and
  every service message of this page load uses it (i18n.set_language_provider).
- Each account remembers its own choice (settings table, key
  "ui_language.user.<id>"); the login page starts in the language last
  chosen on this PC ("ui_language.last").
- Arabic turns the page right-to-left.
"""

from typing import Any, Dict, Optional

import streamlit as st

from src.data.repositories.settings_repository import SettingsRepository
from src.utils.i18n import ENGLISH, LANGUAGES, is_rtl, set_language_provider, t
from src.utils.logger import get_logger

logger = get_logger(__name__)

LANG_KEY = "ui_language"                    # the language (plain state, survives pages without the switch)
WIDGET_KEY = "ui_language_switch"           # the switch's own state
LOADED_FOR_KEY = "ui_language_loaded_for"   # user ID whose saved choice is already applied
LAST_SETTING = "ui_language.last"


def _user_setting(user_id: int) -> str:
    return f"ui_language.user.{user_id}"


def page_language() -> str:
    """The language of the page now running (English outside a page)."""
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is None:
        return ENGLISH
    return st.session_state.get(LANG_KEY, ENGLISH)


def _read(key: str) -> Optional[str]:
    try:
        value = SettingsRepository().get(key)
    except Exception as e:      # the settings table is missing in a very old database
        logger.warning(f"Could not read the language setting: {e}")
        return None
    return value if value in LANGUAGES else None


def _save(key: str, value: str) -> None:
    try:
        SettingsRepository().set(key, value, "Language of the app (en / ar)")
    except Exception as e:
        logger.warning(f"Could not save the language setting: {e}")


def setup_language() -> None:
    """Call first on every page load: picks the language and points i18n at it."""
    set_language_provider(page_language)
    if LANG_KEY not in st.session_state:
        st.session_state[LANG_KEY] = _read(LAST_SETTING) or ENGLISH


def apply_user_language(user: Optional[Dict[str, Any]]) -> None:
    """After sign-in: switch once to the account's saved language."""
    if not user or st.session_state.get(LOADED_FOR_KEY) == user['id']:
        return
    st.session_state[LOADED_FOR_KEY] = user['id']
    saved = _read(_user_setting(user['id']))
    if saved:
        st.session_state[LANG_KEY] = saved
    else:   # first time: keep the language they signed in with
        _save(_user_setting(user['id']), st.session_state.get(LANG_KEY, ENGLISH))


def _on_change(user_id: Optional[int]) -> None:
    lang = st.session_state.get(WIDGET_KEY)
    if lang not in LANGUAGES:      # a click on the selected button clears it: keep the language
        return
    st.session_state[LANG_KEY] = lang
    _save(LAST_SETTING, lang)
    if user_id:
        _save(_user_setting(user_id), lang)


def render_language_switch(user: Optional[Dict[str, Any]] = None, sidebar: bool = True) -> None:
    """English / العربية buttons (sidebar after sign-in, top of the login page before)."""
    where = st.sidebar if sidebar else st
    st.session_state[WIDGET_KEY] = st.session_state.get(LANG_KEY, ENGLISH)
    where.segmented_control(
        "🌐 " + t("Language"), options=list(LANGUAGES), format_func=LANGUAGES.get,
        key=WIDGET_KEY, on_change=_on_change, args=(user['id'] if user else None,),
        selection_mode="single",
    )


RTL_CSS = """
<style>
/* Arabic: the page reads right to left */
[data-testid="stAppViewContainer"], [data-testid="stSidebar"], [data-testid="stDialog"],
[data-testid="stPopoverBody"], [data-baseweb="popover"] { direction: rtl; }
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], label, h1, h2, h3, h4, h5, h6,
[data-testid="stAlertContentInfo"], [data-testid="stAlertContentWarning"],
[data-testid="stAlertContentError"], [data-testid="stAlertContentSuccess"] { text-align: right; }
/* Lists indent from the right */
[data-testid="stMarkdownContainer"] ul, [data-testid="stMarkdownContainer"] ol {
    padding-right: 1.5em; padding-left: 0; }
/* Arabic letters: a font that has them (icons keep their own icon font) */
html, body, [class*="st-"]:not([data-testid="stIconMaterial"]), button, input, textarea, select {
    font-family: "Source Sans Pro", "Segoe UI", Tahoma, "Noto Naskh Arabic", Arial, sans-serif; }
/* Codes, usernames, numbers typed by hand, tables and charts stay left to right */
code, pre, input[type="number"], input[type="password"], [data-testid="stDataFrame"],
[data-testid="stTable"], [data-testid="stVegaLiteChart"], [data-testid="stPlotlyChart"],
[data-testid="stArrowVegaLiteChart"], .stDateInput input, .stTimeInput input { direction: ltr; }
[data-testid="stDataFrame"], [data-testid="stTable"] { text-align: left; }
/* The sidebar's collapse arrow and the metric arrows point the right way */
[data-testid="stMetricDelta"] svg { transform: scaleX(-1); }
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] { transform: scaleX(-1); }
</style>
"""


def apply_direction() -> None:
    """Right-to-left page styles while Arabic is on."""
    if is_rtl(st.session_state.get(LANG_KEY, ENGLISH)):
        st.html(RTL_CSS)


def column_labels(columns, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    column_config for st.dataframe / st.data_editor that shows `columns`
    (English names, still used by the code) with translated headers.
    Entries already in `config` are kept as they are.
    """
    out: Dict[str, Any] = dict(config or {})
    for name in columns:
        if name not in out and isinstance(name, str) and name:
            out[name] = st.column_config.Column(t(name))
    return out


def _column_names(data: Any):
    """Column names of a table given to st.dataframe: a DataFrame, a list of dicts, or a dict of columns."""
    columns = getattr(data, "columns", None)
    if columns is not None:
        return list(columns)
    if isinstance(data, dict):
        return list(data)
    if isinstance(data, (list, tuple)) and data and isinstance(data[0], dict):
        return list(data[0])
    return []


def dataframe(data: Any = None, *, column_config: Optional[Dict[str, Any]] = None, **kwargs: Any):
    """st.dataframe with the column headers in the current language (the data keeps its English names)."""
    return st.dataframe(data, column_config=column_labels(_column_names(data), column_config), **kwargs)


def data_editor(data: Any, *, column_config: Optional[Dict[str, Any]] = None, **kwargs: Any):
    """st.data_editor with translated column headers; edits still use the English column names."""
    return st.data_editor(data, column_config=column_labels(_column_names(data), column_config), **kwargs)
