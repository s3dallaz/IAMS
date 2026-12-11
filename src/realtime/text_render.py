"""
Arabic (and mixed Arabic / English) text on video frames.

cv2.putText draws Latin letters only. Arabic letters change shape with
their neighbours and run right to left, so this module:
  1. splits the line into right-to-left and left-to-right pieces
     (fpdf2's bidi code: a name or a number inside Arabic text stays LTR),
  2. shapes each piece with HarfBuzz (uharfbuzz): Arabic in Noto Naskh
     Arabic, Latin letters and digits in Noto Sans,
  3. fills the letter outlines with cv2.fillPoly (anti-aliased).

A finished line is kept as a mask (most bar texts repeat for many frames),
so drawing it again costs only the blend (~0.3 ms).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

FONTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
ARABIC_FONT = FONTS_DIR / "NotoNaskhArabic-Bold.ttf"
LATIN_FONT = FONTS_DIR / "NotoSans-Bold.ttf"

_SHIFT = 4                    # fillPoly sub-pixel bits
_CURVE_STEPS = 6              # straight pieces per curve


def available() -> bool:
    """True when the fonts and uharfbuzz are installed (else the caller draws English)."""
    try:
        import uharfbuzz  # noqa: F401
        from fpdf.bidi import BidiParagraph  # noqa: F401
    except ImportError:
        return False
    return ARABIC_FONT.exists() and LATIN_FONT.exists()


class _Font:
    def __init__(self, path: Path):
        import uharfbuzz as hb
        self.hb = hb
        face = hb.Face(hb.Blob.from_file_path(str(path)))
        self.font = hb.Font(face)
        self.upem = face.upem

    def has(self, ch: str) -> bool:
        return self.font.get_nominal_glyph(ord(ch)) is not None

    def shape(self, text: str, rtl: bool):
        buf = self.hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        buf.direction = "rtl" if rtl else "ltr"
        self.hb.shape(self.font, buf)
        return buf.glyph_infos, buf.glyph_positions


@lru_cache(maxsize=1)
def _fonts() -> Tuple[_Font, _Font]:
    return _Font(ARABIC_FONT), _Font(LATIN_FONT)


class _PolygonPen:
    """Collects glyph outlines as polygons (pixel coordinates, fillPoly fixed point)."""

    def __init__(self, scale: float, x0: float, baseline: float):
        self.scale, self.x0, self.baseline = scale, x0, baseline
        self.contours: List[np.ndarray] = []
        self._points: List[Tuple[float, float]] = []

    def _px(self, p) -> Tuple[float, float]:
        return self.x0 + p[0] * self.scale, self.baseline - p[1] * self.scale

    def moveTo(self, p):
        self._end()
        self._points = [self._px(p)]

    def lineTo(self, p):
        self._points.append(self._px(p))

    def qCurveTo(self, *points):
        # TrueType: several off-curve points have implied on-curve points between them
        start = self._points[-1]
        controls = [self._px(p) for p in points[:-1]]
        end = self._px(points[-1])
        for i, c in enumerate(controls):
            to = end if i == len(controls) - 1 else ((c[0] + controls[i + 1][0]) / 2, (c[1] + controls[i + 1][1]) / 2)
            for k in range(1, _CURVE_STEPS + 1):
                s = k / _CURVE_STEPS
                self._points.append(((1 - s) ** 2 * start[0] + 2 * (1 - s) * s * c[0] + s * s * to[0],
                                     (1 - s) ** 2 * start[1] + 2 * (1 - s) * s * c[1] + s * s * to[1]))
            start = to

    def curveTo(self, c1, c2, p):
        a, b, c, d = self._points[-1], self._px(c1), self._px(c2), self._px(p)
        for k in range(1, _CURVE_STEPS + 1):
            s = k / _CURVE_STEPS
            u = 1 - s
            self._points.append((u ** 3 * a[0] + 3 * u * u * s * b[0] + 3 * u * s * s * c[0] + s ** 3 * d[0],
                                 u ** 3 * a[1] + 3 * u * u * s * b[1] + 3 * u * s * s * c[1] + s ** 3 * d[1]))

    def closePath(self):
        self._end()

    endPath = closePath

    def _end(self):
        if len(self._points) > 2:
            self.contours.append((np.array(self._points) * (1 << _SHIFT)).astype(np.int32))
        self._points = []


def _pieces(text: str, rtl: bool):
    """(text, is_rtl) pieces in drawing order, left to right."""
    from fpdf.bidi import BidiParagraph
    from fpdf.enums import TextDirection
    base = TextDirection.RTL if rtl else TextDirection.LTR
    fragments = BidiParagraph(text, base_direction=base).get_bidi_fragments()
    pieces = [(fragment, direction == TextDirection.RTL) for fragment, direction in fragments]
    return list(reversed(pieces)) if rtl else pieces


def _font_runs(piece: str, arabic: _Font, latin: _Font) -> List[Tuple[str, _Font]]:
    """
    The piece cut where the font changes: Arabic letters in Naskh, the rest
    (Latin letters, and the signs Naskh lacks: ( ) + - / %) in Sans.
    Spaces stay with the run they are in.
    """
    runs: List[Tuple[str, _Font]] = []
    for ch in piece:
        if ch == " " and runs:
            font = runs[-1][1]
        elif ord(ch) >= 0x0600 and arabic.has(ch):
            font = arabic
        else:
            font = latin if latin.has(ch) or not arabic.has(ch) else arabic
        if runs and runs[-1][1] is font:
            runs[-1] = (runs[-1][0] + ch, font)
        else:
            runs.append((ch, font))
    return runs


@lru_cache(maxsize=256)
def text_mask(text: str, size_px: int, rtl: bool = True) -> np.ndarray:
    """
    The text as an anti-aliased 8-bit mask (255 = ink). size_px is the
    font size (em) in pixels; the mask is size_px * 1.6 high, the baseline
    at size_px * 1.15.
    """
    arabic, latin = _fonts()
    height = int(size_px * 1.6)
    baseline = size_px * 1.15
    shaped = []
    total = 0.0
    for piece, piece_rtl in _pieces(text, rtl):
        runs = _font_runs(piece, arabic, latin)
        for run, font in (reversed(runs) if piece_rtl else runs):
            infos, positions = font.shape(run, piece_rtl)
            scale = size_px / font.upem
            shaped.append((font, scale, infos, positions))
            total += sum(p.x_advance for p in positions) * scale
    width = max(1, int(np.ceil(total)) + 2)
    mask = np.zeros((height, width), np.uint8)
    contours: List[np.ndarray] = []
    x = 1.0
    for font, scale, infos, positions in shaped:
        for info, pos in zip(infos, positions):
            pen = _PolygonPen(scale, x + pos.x_offset * scale, baseline - pos.y_offset * scale)
            font.font.draw_glyph_with_pen(info.codepoint, pen)
            pen._end()
            contours.extend(pen.contours)
            x += pos.x_advance * scale
    if contours:
        cv2.fillPoly(mask, contours, 255, cv2.LINE_AA, shift=_SHIFT)
    mask.setflags(write=False)
    return mask


def draw_text(image: np.ndarray, text: str, size_px: int, right: Optional[int] = None,
              left: Optional[int] = None, middle_y: int = 0, max_width: Optional[int] = None,
              color=(255, 255, 255), rtl: bool = True) -> None:
    """
    Draw `text` on `image` (BGR, in place), vertically centred on middle_y,
    its right edge at `right` (or its left edge at `left`); shrunk to
    max_width when wider.
    """
    mask = text_mask(text, int(size_px), rtl)
    if max_width and mask.shape[1] > max_width:
        f = max_width / mask.shape[1]
        mask = cv2.resize(mask, (max_width, max(1, int(mask.shape[0] * f))), interpolation=cv2.INTER_AREA)
    mh, mw = mask.shape
    x0 = (right - mw) if right is not None else (left or 0)
    y0 = middle_y - mh // 2
    # Clip to the image
    ih, iw = image.shape[:2]
    sx, sy = max(0, -x0), max(0, -y0)
    ex, ey = min(mw, iw - x0), min(mh, ih - y0)
    if ex <= sx or ey <= sy:
        return
    region = image[y0 + sy:y0 + ey, x0 + sx:x0 + ex]
    alpha = mask[sy:ey, sx:ex, None].astype(np.float32) / 255.0
    region[:] = (region * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)
