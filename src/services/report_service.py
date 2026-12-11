"""
Report Service for CSV export and PDF document generation.

Provides formatted CSV export and PDF reports for:
1. Filtered attendance history
2. Individual student attendance reports
3. Session and course attendance reports
"""

import io
import csv
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
from fpdf import FPDF

from src.services.attendance_service import marked_by_label
from src.services.statistics_service import StatisticsService
from src.utils.i18n import ENGLISH, current_language, is_rtl, t, tc, tm, use_language
from src.utils.logger import get_logger

logger = get_logger(__name__)

# A session PDF lists at most this many absent students (the CSV lists all)
PDF_MAX_ABSENT_ROWS = 300


def _rate(value: Optional[float]) -> str:
    return f"{value}%" if value is not None else "—"


FONTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
_FONT_FILES = {
    ("NotoSans", ""): "NotoSans-Regular.ttf",
    ("NotoSans", "B"): "NotoSans-Bold.ttf",
    ("NotoSans", "I"): "NotoSans-Italic.ttf",
    ("NotoNaskh", ""): "NotoNaskhArabic-Regular.ttf",
    ("NotoNaskh", "B"): "NotoNaskhArabic-Bold.ttf",
}


def _unicode_fonts_ready() -> bool:
    """Arabic needs the Noto fonts (assets/fonts) and uharfbuzz to join its letters."""
    try:
        import uharfbuzz  # noqa: F401
    except ImportError:
        return False
    return all((FONTS_DIR / name).exists() for name in _FONT_FILES.values())


def _status_label(record: Dict[str, Any]) -> str:
    """'PRESENT' / 'LEFT EARLY' (in Arabic: the word for it)."""
    if record.get('left_early'):
        return t("LEFT EARLY")
    return t(str(record.get('status') or '—').upper())


class AttendancePDF(FPDF):
    """
    FPDF with the report's header, footer and styling.

    Text uses the Noto fonts, so Arabic (names, or the whole report in
    Arabic) prints properly; in Arabic the page runs right to left. Without
    those fonts it falls back to the built-in Helvetica (Latin letters only)
    and an English report.
    """

    def __init__(self, title_text: str = "Attendance Report", unicode_fonts: Optional[bool] = None):
        super().__init__(orientation='P', unit='mm', format='A4')
        self.unicode_fonts = _unicode_fonts_ready() if unicode_fonts is None else unicode_fonts
        self.rtl = self.unicode_fonts and is_rtl()
        if self.unicode_fonts:
            for (family, style), name in _FONT_FILES.items():
                self.add_font(family, style, FONTS_DIR / name)
            # Latin letters and digits in Sans, Arabic letters in Naskh (the fallback)
            self.family_name = "NotoSans"
            self.set_fallback_fonts(["NotoSans", "NotoNaskh"], exact_match=False)
            self.set_text_shaping(True)
        else:
            self.family_name = "Helvetica"
        # Short page-count placeholder: the footer keeps its width as a gap
        self.alias_nb_pages("{T}")
        self.title_text = title_text
        self.set_auto_page_break(auto=True, margin=15)

    def use_font(self, style: str = '', size: float = 10) -> None:
        if self.family_name == "NotoNaskh":
            style = style.replace('I', '')   # Naskh has no italic
        self.set_font(self.family_name, style, size)

    def row(self, cells: List[tuple], height: float, border: Any = 0, fill: bool = False,
            new_line: bool = True) -> None:
        """
        Cells side by side from the current position: (text, width, align)
        each; width 0 = the rest of the line. In Arabic the order and the
        alignment are mirrored, so the first cell is on the right.
        """
        widths = [width for _, width, _ in cells]
        if 0 in widths:
            rest = self.l_margin + self.epw - self.get_x() - sum(widths)
            widths = [width or rest for width in widths]
        items = [(text, width, align) for (text, _, align), width in zip(cells, widths)]
        if self.rtl:
            flip = {'L': 'R', 'R': 'L'}
            items = [(text, width, flip.get(align, align)) for text, width, align in reversed(items)]
        for text, width, align in items:
            self.cell(width, height, str(text), border=border, align=align, fill=fill,
                      new_x='RIGHT', new_y='TOP')
        if new_line:
            self.ln(height)

    def header(self):
        self.use_font('B', 14)
        self.set_text_color(30, 41, 59)  # Dark slate
        self.row([(self.title_text, 0, 'L')], 10)
        self.use_font('I', 8)
        self.set_text_color(100, 116, 139)
        when = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.row([(t("Generated on {when} - Intelligent Attendance Monitoring System", when=when), 0, 'L')], 5)
        self.set_draw_color(226, 232, 240)
        self.line(self.l_margin, self.get_y() + 2, self.epw + self.l_margin, self.get_y() + 2)
        self.ln(6)

    def footer(self):
        self.set_y(-15)
        self.use_font('I', 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 10, t("Page {page}/{total}", page=self.page_no(), total=self.str_alias_nb_pages), align='C')

    def normalize_text(self, text):
        if not self.unicode_fonts:
            # The built-in Helvetica font covers Latin-1 only: print dashes as
            # '-' and any other character it lacks (e.g. Arabic letters) as '?'
            # instead of failing the whole report
            text = text.replace('—', '-').replace('–', '-')
            text = text.encode('latin-1', errors='replace').decode('latin-1')
        return super().normalize_text(text)

    def table_header(self, columns: List[tuple]) -> None:
        """A dark header row: (title, width) each."""
        self.set_fill_color(30, 41, 59)
        self.set_text_color(255, 255, 255)
        self.use_font('B', 8)
        self.row([(title, width, 'C') for title, width in columns], 7, border=1, fill=True)
        self.use_font('', 8)
        self.set_text_color(15, 23, 42)

    def table_row(self, index: int, cells: List[tuple]) -> None:
        """A table row; every second one shaded. Text too wide for its column is made smaller, then cut."""
        fill_row = (index % 2 == 1)
        if fill_row:
            self.set_fill_color(248, 250, 252)
        else:
            self.set_fill_color(255, 255, 255)
        dots = "…" if self.unicode_fonts else "..."
        fitted = []
        for text, width, align in cells:
            text, size = str(text), 8
            self.use_font('', size)
            while size > 6 and self.get_string_width(text) > width - 2:
                size -= 0.5
                self.use_font('', size)
            if self.get_string_width(text) > width - 2:   # still too wide at the smallest size
                while len(text) > 1 and self.get_string_width(text + dots) > width - 2:
                    text = text[:-1]
                text = text.rstrip() + dots
            fitted.append((text, width, align, size))
        if self.rtl:
            flip = {'L': 'R', 'R': 'L'}
            fitted = [(text, width, flip.get(align, align), size) for text, width, align, size in reversed(fitted)]
        for text, width, align, size in fitted:
            self.use_font('', size)
            self.cell(width, 6, text, border=1, align=align, fill=fill_row, new_x='RIGHT', new_y='TOP')
        self.ln(6)
        self.use_font('', 8)

    def info_box(self, lines: List[List[tuple]], label_widths: tuple, value_width: float) -> None:
        """The grey box under the title: lines of two (label, value) pairs."""
        self.set_fill_color(248, 250, 252)
        self.set_draw_color(203, 213, 225)
        self.rect(self.l_margin, self.get_y(), self.epw, 6 * len(lines) + 6, 'FD')
        self.set_y(self.get_y() + 3)
        self.set_text_color(15, 23, 42)
        inner = self.epw - 8
        for pairs in lines:
            self.set_x(self.l_margin + 4)
            cells = []
            for i, (label, value) in enumerate(pairs):
                label_w = label_widths[i]
                value_w = value_width if i == 0 else inner - sum(label_widths) - value_width
                cells += [(label, label_w, 'L', 'B'), (value, value_w, 'L', '')]
            self._styled_row(cells)
        self.ln(4)

    def _styled_row(self, cells: List[tuple]) -> None:
        """row(), but each cell with its own font style (bold labels)."""
        if self.rtl:
            cells = [(text, width, {'L': 'R', 'R': 'L'}.get(align, align), style)
                     for text, width, align, style in reversed(cells)]
        for text, width, align, style in cells:
            self.use_font(style, 10)
            self.cell(width, 6, str(text), align=align, new_x='RIGHT', new_y='TOP')
        self.ln(6)

    def section_title(self, text: str) -> None:
        self.use_font('B', 11)
        self.set_text_color(30, 41, 59)
        self.row([(text, 0, 'L')], 7)

    def metrics_grid(self, metrics: List[tuple]) -> None:
        """Labels over values, one column each."""
        col_w = self.epw / len(metrics)
        self.set_fill_color(241, 245, 249)
        self.use_font('B', 8)
        self.set_text_color(71, 85, 105)
        self.row([(label, col_w, 'C') for label, _ in metrics], 6, border=1, fill=True)
        self.use_font('B', 11)
        self.set_text_color(15, 23, 42)
        self.row([(value, col_w, 'C') for _, value in metrics], 8, border=1)
        self.ln(4)


class ReportService:
    """
    Service layer for generating CSV and PDF reports.
    """
    
    def __init__(self, database_path: Optional[Path] = None, statistics_service: Optional[StatisticsService] = None):
        """
        Initialize ReportService.
        
        Args:
            database_path: Optional database path
            statistics_service: Injected StatisticsService instance (optional)
        """
        self.statistics_service = statistics_service or StatisticsService(database_path)

    # ========================================================================
    # CSV Generation
    # ========================================================================

    def export_attendance_history_csv(self, records: List[Dict[str, Any]]) -> str:
        """
        Export a list of attendance history records to CSV formatted string.
        
        Args:
            records: List of attendance history dictionaries
            
        Returns:
            CSV content as string
        """
        output = io.StringIO()
        writer = csv.writer(output)
        
        headers = [
            "Record ID",
            "Student ID",
            "Student Name",
            "Department",
            "Course Code",
            "Session Name",
            "Session Start Time",
            "Marked Time",
            "Status",
            "Detection Confidence",
            "Liveness Score",
            "Marked By",
            "Notes"
        ]
        writer.writerow(headers)
        
        for r in records:
            writer.writerow([
                r.get('record_id', ''),
                r.get('student_id', ''),
                r.get('student_name', ''),
                r.get('student_department', '') or '',
                r.get('course_code', '') or '',
                r.get('session_name', ''),
                r.get('session_start_time', ''),
                r.get('marked_at', ''),
                r.get('status', '').upper() + (" (LEFT EARLY)" if r.get('left_early') else ""),
                f"{r.get('detection_confidence', 0):.2f}" if r.get('detection_confidence') is not None else '',
                f"{r.get('liveness_score', 0):.2f}" if r.get('liveness_score') is not None else '',
                r.get('marked_by', ''),
                r.get('notes', '') or ''
            ])
            
        return output.getvalue()

    def export_student_summary_csv(self, student_stats: Dict[str, Any]) -> str:
        """
        Export a student's attendance summary and history to CSV string.
        
        Args:
            student_stats: Dictionary from StatisticsService.get_student_statistics
            
        Returns:
            CSV content as string
        """
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Summary Header
        writer.writerow(["STUDENT ATTENDANCE REPORT"])
        writer.writerow(["Student ID", student_stats.get('student_id', '')])
        writer.writerow(["Student Name", student_stats.get('name', '')])
        writer.writerow(["Department", student_stats.get('department', '')])
        writer.writerow(["Sessions With Attendance Records", student_stats.get('total_sessions', 0)])
        writer.writerow(["Present Count", student_stats.get('present_count', 0)])
        writer.writerow(["Late Count", student_stats.get('late_count', 0)])
        writer.writerow(["Expected Sessions (closed)", student_stats.get('expected_sessions', 0)])
        writer.writerow(["Absences (closed sessions)", student_stats.get('absent_count', 0)])
        writer.writerow(["Attendance Rate", _rate(student_stats.get('attendance_percentage'))])
        writer.writerow([])
        
        # History Table: attended sessions, then the closed sessions missed
        writer.writerow(["Session Name", "Course", "Session Time", "Marked Time", "Status", "Confidence", "Marked By"])
        for r in student_stats.get('history', []):
            writer.writerow([
                r.get('session_name', ''),
                r.get('course_code', '') or '',
                r.get('session_start_time', ''),
                r.get('marked_at', ''),
                r.get('status', '').upper(),
                f"{r.get('detection_confidence', 0):.2f}" if r.get('detection_confidence') is not None else '',
                marked_by_label(r.get('marked_by'), r.get('verified_by'))
            ])
        for r in student_stats.get('missed_sessions', []):
            writer.writerow([
                r.get('session_name', ''),
                r.get('course_code', '') or '',
                r.get('session_start_time', ''),
                '',
                'ABSENT',
                '',
                ''
            ])
        
        return output.getvalue()

    def export_session_summary_csv(self, session_stats: Dict[str, Any]) -> str:
        """
        Export a session's attendance statistics and every expected student
        (present, late and absent) to CSV string.
        
        Args:
            session_stats: Dictionary from StatisticsService.get_session_statistics
        
        Returns:
            CSV content as string
        """
        output = io.StringIO()
        writer = csv.writer(output)
        
        writer.writerow(["SESSION ATTENDANCE REPORT"])
        writer.writerow(["Session Name", session_stats.get('session_name', '')])
        writer.writerow(["Course Code", session_stats.get('course_code', '')])
        if session_stats.get('section_name'):
            writer.writerow(["Section", session_stats['section_name']])
            writer.writerow(["Instructor", session_stats.get('instructor_name') or ''])
        writer.writerow(["Start Time", session_stats.get('start_time', '')])
        writer.writerow(["Status", session_stats.get('status', '').upper()])
        started = session_stats.get('absence_supported', False)
        not_started = "Session not started yet"
        writer.writerow(["Expected Students", session_stats.get('expected_students') if started else not_started])
        writer.writerow(["Total Marked", session_stats.get('total_marked', 0)])
        writer.writerow(["Present Count", session_stats.get('present_count', 0)])
        writer.writerow(["Late Count", session_stats.get('late_count', 0)])
        writer.writerow(["Left Early (missed a check)", session_stats.get('left_early_count', 0)])
        writer.writerow(["Absences", session_stats.get('absent_count') if started else not_started])
        writer.writerow(["Attendance Rate", _rate(session_stats.get('attendance_percentage')) if started else not_started])
        writer.writerow([])
        
        writer.writerow(["Student ID", "Student Name", "Department", "Marked Time", "Arrived", "Status",
                         "Confidence", "Liveness", "Marked By"])
        rows = self.statistics_service.get_session_roster(session_stats['session_id']) if started else []
        for r in rows:
            writer.writerow([
                r.get('student_id', ''),
                r.get('name', ''),
                r.get('department', '') or '',
                r.get('marked_at', '') or '',
                r.get('arrived_at', '') or '',   # present / late judged by it (empty = Marked Time)
                r.get('status', '').upper(),
                f"{r['detection_confidence']:.2f}" if r.get('detection_confidence') is not None else '',
                f"{r['liveness_score']:.2f}" if r.get('liveness_score') is not None else '',
                marked_by_label(r.get('marked_by'), r.get('verified_by'))
            ])
        
        return output.getvalue()

    # ========================================================================
    # PDF Generation
    # ========================================================================

    @staticmethod
    def _pdf_language(language: Optional[str]) -> Optional[str]:
        """The report's language; English when the Arabic fonts are missing."""
        if language is None:
            language = current_language()
        return language if language == ENGLISH or _unicode_fonts_ready() else ENGLISH

    def generate_student_report_pdf(self, student_stats: Dict[str, Any],
                                    language: Optional[str] = None) -> bytes:
        """
        Generate a PDF document for an individual student attendance report.

        Args:
            student_stats: Dictionary from StatisticsService.get_student_statistics
            language: 'en' or 'ar' (default: the current language)

        Returns:
            PDF file bytes
        """
        with use_language(self._pdf_language(language)):
            return self._student_report_pdf(student_stats)

    def _student_report_pdf(self, student_stats: Dict[str, Any]) -> bytes:
        pdf = AttendancePDF(title_text=t("Student Attendance Report"))
        pdf.add_page()

        # Student Info Box
        status_text = tc("student", "Active") if student_stats.get('is_active') else tc("student", "Inactive")
        pdf.info_box([
            [(t("Student Name") + ":", student_stats.get('name') or '—'),
             (t("Student ID") + ":", student_stats.get('student_id') or '—')],
            [(t("Department") + ":", student_stats.get('department') or '—'),
             (t("Profile Status") + ":", status_text)],
        ], label_widths=(40, 35), value_width=55)

        pdf.ln(6)

        # Key Metrics Grid
        pdf.section_title(t("Attendance Performance Summary"))
        pdf.metrics_grid([
            (t("Expected (closed)"), str(student_stats.get('expected_sessions', 0))),
            (t("Present"), str(student_stats.get('present_count', 0))),
            (t("Late"), str(student_stats.get('late_count', 0))),
            (t("Absent"), str(student_stats.get('absent_count', 0))),
            (t("Attendance"), _rate(student_stats.get('attendance_percentage'))),
            (t("On-time Rate"), f"{student_stats.get('punctuality_percentage', 0)}%")
        ])

        # History Table
        pdf.section_title(t("Attendance Records History"))
        pdf.table_header([
            (t("Session Name"), 65),
            (t("Course"), 30),
            (t("Marked Time"), 45),
            (t("Status"), 25),
            (t("Marked By"), 25)
        ])

        # Attended sessions, then the closed sessions missed
        history = list(student_stats.get('history', [])) + [
            {**r, 'status': 'absent', 'marked_at': '—', 'marked_by': None}
            for r in student_stats.get('missed_sessions', [])
        ]
        if not history:
            pdf.row([(t("No attendance records recorded for this student."), pdf.epw, 'C')], 8, border=1)
        else:
            for i, r in enumerate(history):
                pdf.table_row(i, [
                    (str(r.get('session_name', '—'))[:35], 65, 'L'),
                    (str(r.get('course_code') or '—')[:15], 30, 'L'),
                    (str(r.get('marked_at', '—'))[:19], 45, 'C'),
                    (_status_label(r), 25, 'C'),
                    (tm(marked_by_label(r.get('marked_by'), r.get('verified_by')))[:30] or '—', 25, 'C'),
                ])

        return bytes(pdf.output())

    def generate_session_report_pdf(self, session_stats: Dict[str, Any],
                                    language: Optional[str] = None) -> bytes:
        """
        Generate a PDF document for a session attendance report.

        Args:
            session_stats: Dictionary from StatisticsService.get_session_statistics
            language: 'en' or 'ar' (default: the current language)

        Returns:
            PDF file bytes
        """
        with use_language(self._pdf_language(language)):
            return self._session_report_pdf(session_stats)

    def _session_report_pdf(self, session_stats: Dict[str, Any]) -> bytes:
        pdf = AttendancePDF(title_text=t("Session Attendance Report"))
        pdf.add_page()

        # Session Metadata Box
        lines = [
            [(t("Session Name") + ":", session_stats.get('session_name') or '—'),
             (t("Course Code") + ":", session_stats.get('course_code') or '—')],
            [(t("Start Time") + ":", session_stats.get('start_time') or '—'),
             (t("Status") + ":", t(str(session_stats.get('status') or '—').upper()))],
        ]
        if session_stats.get('section_name'):
            lines.append([(t("Section") + ":", session_stats['section_name']),
                          (t("Instructor") + ":", session_stats.get('instructor_name') or '—')])
        pdf.info_box(lines, label_widths=(35, 30), value_width=60)

        pdf.ln(6)

        # Performance Summary Metrics
        pdf.section_title(t("Session Attendance Metrics"))
        started = session_stats.get('absence_supported', False)
        pdf.metrics_grid([
            (t("Expected"), str(session_stats.get('expected_students')) if started else "—"),
            (t("Present"), str(session_stats.get('present_count', 0))),
            (t("Late"), str(session_stats.get('late_count', 0))),
            (t("Absent"), str(session_stats.get('absent_count')) if started else "—"),
            (t("Attendance"), _rate(session_stats.get('attendance_percentage'))),
            (t("On-time Rate"), f"{session_stats.get('punctuality_percentage', 0)}%")
        ])

        # Records Table
        pdf.section_title(t("Recorded Student Attendance"))
        pdf.table_header([
            (t("Student ID"), 35),
            (t("Student Name"), 60),
            (t("Department"), 35),
            (t("Status"), 25),
            (t("Marked At"), 35)
        ])

        records = session_stats.get('records', [])
        if not records:
            pdf.row([(t("No student attendance records logged for this session."), pdf.epw, 'C')], 8, border=1)
        else:
            for i, r in enumerate(records):
                pdf.table_row(i, [
                    (str(r.get('student_id', '—'))[:15], 35, 'L'),
                    (str(r.get('student_name', '—'))[:30], 60, 'L'),
                    (str(r.get('student_department') or '—')[:18], 35, 'L'),
                    (t(str(r.get('status', '—')).upper()), 25, 'C'),
                    (str(r.get('marked_at', '—'))[:19], 35, 'C'),
                ])

        if started:
            self._add_absent_students_table(pdf, session_stats)

        return bytes(pdf.output())

    def _add_absent_students_table(self, pdf: AttendancePDF, session_stats: Dict[str, Any]) -> None:
        """List the session's absent students (at most PDF_MAX_ABSENT_ROWS; the CSV has all)."""
        absent = self.statistics_service.get_session_roster(session_stats['session_id'], status='absent')
        pdf.ln(6)
        pdf.section_title(t("Absent Students ({count})", count=len(absent)))
        if not absent:
            pdf.use_font('', 9)
            pdf.row([(t("Nobody was absent."), 0, 'L')], 6)
            return

        pdf.table_header([(t("Student ID"), 45), (t("Student Name"), 90), (t("Department"), 55)])
        for i, r in enumerate(absent[:PDF_MAX_ABSENT_ROWS]):
            pdf.table_row(i, [
                (str(r.get('student_id', '—'))[:20], 45, 'L'),
                (str(r.get('name', '—'))[:45], 90, 'L'),
                (str(r.get('department') or '—')[:28], 55, 'L'),
            ])
        if len(absent) > PDF_MAX_ABSENT_ROWS:
            pdf.use_font('I', 8)
            more = f"{len(absent) - PDF_MAX_ABSENT_ROWS:,}"
            pdf.row([(t("... and {count} more - the CSV report lists every student.", count=more), 0, 'L')], 6)
