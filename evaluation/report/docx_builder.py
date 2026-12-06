"""
Small helpers that write WordprocessingML in the exact formats used by the
IAMS report v4 (styles H1/H2/H3, ALLtext, Table Caption, Fig caption, the
three-line tables, the one-column figure tables and the CITATION fields).
"""

import re
import struct
from xml.sax.saxutils import escape

COLOR = '<w:color w:val="000000"/>'


def _rpr(bold=False, italic=False, extra=""):
    return ("<w:rPr>" + ("<w:b/><w:bCs/>" if bold else "") + ("<w:i/><w:iCs/>" if italic else "")
            + COLOR + extra + "</w:rPr>")


def _t(text):
    return f'<w:t xml:space="preserve">{escape(text)}</w:t>'


class Builder:
    def __init__(self, citations, start_id=900000):
        self.citations = citations          # tag -> (in-text "(Author et al., Year)", year-only "(Year)")
        self.next_id = start_id
        self.bookmarks = []

    def uid(self):
        self.next_id += 1
        return self.next_id

    def para_id(self):
        return f"{self.uid() & 0x7FFFFFFF:08X}"

    # -- inline text: **bold**, *italic*, {cite:Tag}, {citeyear:Tag} ------------------------
    def runs(self, text, bold=False):
        out = []
        for part in re.split(r"(\{cite(?:year)?:[A-Za-z0-9]+\}|\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not part:
                continue
            m = re.fullmatch(r"\{(cite|citeyear):([A-Za-z0-9]+)\}", part)
            if m:
                out.append(self.citation(m.group(2), year_only=(m.group(1) == "citeyear")))
            elif part.startswith("**"):
                out.append(f"<w:r>{_rpr(True)}{_t(part[2:-2])}</w:r>")
            elif part.startswith("*"):
                out.append(f"<w:r>{_rpr(bold, True)}{_t(part[1:-1])}</w:r>")
            else:
                out.append(f"<w:r>{_rpr(bold)}{_t(part)}</w:r>")
        return "".join(out)

    def citation(self, tag, year_only=False):
        full, year = self.citations[tag]
        shown = year if year_only else full
        flag = " \\n" if year_only else ""
        r = f"<w:rPr>{COLOR}</w:rPr>"
        return (f'<w:sdt><w:sdtPr><w:id w:val="-{self.uid()}"/><w:citation/></w:sdtPr><w:sdtContent>'
                f'<w:r>{r}<w:fldChar w:fldCharType="begin"/></w:r>'
                f'<w:r>{r}<w:instrText xml:space="preserve"> CITATION {tag}{flag} \\l 1033 </w:instrText></w:r>'
                f'<w:r>{r}<w:fldChar w:fldCharType="separate"/></w:r>'
                f'<w:r><w:rPr><w:noProof/>{COLOR}</w:rPr>{_t(shown)}</w:r>'
                f'<w:r>{r}<w:fldChar w:fldCharType="end"/></w:r></w:sdtContent></w:sdt>')

    def _bm(self, inner):
        bid = self.uid()
        name = f"_Toc{bid}"
        return f'<w:bookmarkStart w:id="{bid}" w:name="{name}"/>{inner}<w:bookmarkEnd w:id="{bid}"/>'

    # -- blocks ---------------------------------------------------------------------------------
    def p(self, text, indent_first=False, keep_next=False, spacing_after=None):
        ind = "" if indent_first else '<w:ind w:firstLine="0"/>'
        kn = "<w:keepNext/>" if keep_next else ""
        sp = (f'<w:spacing w:after="{spacing_after}" w:line="360" w:lineRule="auto"/>' if spacing_after is not None
              else '<w:spacing w:line="360" w:lineRule="auto"/>')
        return (f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="ALLtext"/>{kn}'
                f'{sp}{ind}<w:rPr>{COLOR}</w:rPr></w:pPr>{self.runs(text)}</w:p>')

    def h1(self, number, title):
        rpr = '<w:rPr><w:b/><w:bCs w:val="0"/><w:noProof w:val="0"/><w:color w:val="000000" w:themeColor="text1"/></w:rPr>'
        inner = (f"<w:r>{rpr}{_t(number)}</w:r><w:r>{rpr}<w:br/>{_t(title)}</w:r>")
        return (f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="H1"/>'
                f'<w:tabs><w:tab w:val="left" w:pos="90"/></w:tabs><w:spacing w:before="383" w:after="306"/>'
                f'<w:ind w:right="44"/><w:jc w:val="center"/>{rpr}</w:pPr>{self._bm(inner)}</w:p>')

    def h2(self, text):
        rpr = ('<w:rPr><w:b/><w:bCs/><w:color w:val="000000" w:themeColor="text1"/><w:sz w:val="32"/>'
               '<w:szCs w:val="32"/></w:rPr>')
        return (f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="H2"/><w:keepNext/>'
                f'<w:spacing w:before="191" w:after="191"/>{rpr}</w:pPr>{self._bm(f"<w:r>{rpr}{_t(text)}</w:r>")}</w:p>')

    def h3(self, text):
        rpr = '<w:rPr><w:b/><w:bCs/><w:color w:val="000000" w:themeColor="text1"/><w:lang w:val="en-US"/></w:rPr>'
        return (f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="H3"/><w:keepNext/>'
                f'<w:spacing w:before="191" w:after="191"/>{rpr}</w:pPr>{self._bm(f"<w:r>{rpr}{_t(text)}</w:r>")}</w:p>')

    def h4(self, text):
        rpr = '<w:rPr><w:b/><w:bCs/><w:color w:val="000000" w:themeColor="text1"/><w:lang w:val="en-US"/></w:rPr>'
        return (f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="H44"/><w:keepNext/>'
                f'<w:spacing w:before="191" w:after="191"/>{rpr}</w:pPr>{self._bm(f"<w:r>{rpr}{_t(text)}</w:r>")}</w:p>')

    def table(self, caption, header, rows, widths):
        """Caption (Table Caption style) + three-line table like Tables 4-1 to 4-4."""
        crpr = ('<w:rPr><w:b/><w:bCs/><w:color w:val="000000" w:themeColor="text1"/><w:sz w:val="20"/>'
                '<w:szCs w:val="20"/></w:rPr>')
        cap = (f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="TableCaption0"/>'
               f'<w:keepNext/>{crpr}</w:pPr>{self._bm(f"<w:r>{crpr}{_t(caption)}</w:r>")}</w:p>')
        total = sum(widths)
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)

        def cell(text, w, head, last_row, keep=True):
            if head:
                borders = ('<w:tcBorders><w:top w:val="double" w:sz="4" w:space="0" w:color="auto"/>'
                           '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/></w:tcBorders>')
            elif last_row:   # the double rule under the last row, as in Tables 1-1 to 4-4
                borders = '<w:tcBorders><w:bottom w:val="double" w:sz="4" w:space="0" w:color="auto"/></w:tcBorders>'
            else:
                borders = ""
            rpr_extra = '<w:rFonts w:eastAsia="Times New Roman"/>'
            paras = []
            for line in str(text).split("\n"):
                body = []
                for part in re.split(r"(\*\*[^*]+\*\*)", line):
                    if not part:
                        continue
                    b = head or part.startswith("**")
                    txt = part[2:-2] if part.startswith("**") else part
                    body.append(f'<w:r><w:rPr>{rpr_extra}{"<w:b/><w:bCs/>" if b else ""}{COLOR}<w:kern w:val="0"/>'
                                f'<w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr>{_t(txt)}</w:r>')
                paras.append(f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr>'
                             f'{"<w:keepNext/>" if keep else ""}<w:widowControl/>'
                             f'<w:spacing w:line="300" w:lineRule="auto"/><w:jc w:val="left"/></w:pPr>{"".join(body)}</w:p>')
            return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{borders}<w:vAlign w:val="center"/></w:tcPr>'
                    + "".join(paras) + "</w:tc>")

        def row(cells, head=False, last=False, keep=True):
            trpr = "<w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if head else "") + '<w:jc w:val="center"/></w:trPr>'
            return (f'<w:tr w14:paraId="{self.para_id()}" w14:textId="77777777">{trpr}'
                    + "".join(cell(c, w, head, last, keep) for c, w in zip(cells, widths)) + "</w:tr>")

        tbl = (f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
               '<w:tblCellMar><w:left w:w="72" w:type="dxa"/><w:right w:w="72" w:type="dxa"/></w:tblCellMar>'
               '<w:tblLook w:val="01E0" w:firstRow="1" w:lastRow="1" w:firstColumn="1" w:lastColumn="1" '
               f'w:noHBand="0" w:noVBand="0"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>'
               + row(header, head=True)
               # keep the caption, header and first rows together; a long table may then break across pages
               + "".join(row(r, last=(i == len(rows) - 1), keep=(i < 2 and i < len(rows) - 1))
                         for i, r in enumerate(rows)) + "</w:tbl>")
        spacer = (f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="ALLtext"/>'
                  f'<w:spacing w:line="360" w:lineRule="auto"/><w:ind w:firstLine="0"/><w:rPr>{COLOR}</w:rPr></w:pPr></w:p>')
        return cap + tbl + spacer

    def figure(self, rel_id, png_path, caption, width_emu=5397500):
        w, h = png_size(png_path)
        cy = int(width_emu * h / w)
        did = self.uid()
        drawing = (f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{width_emu}" cy="{cy}"/>'
                   f'<wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="{did}" name="Picture {did}"/>'
                   '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                   'noChangeAspect="1"/></wp:cNvGraphicFramePr><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                   '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                   '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                   f'<pic:nvPicPr><pic:cNvPr id="{did}" name=""/><pic:cNvPicPr/></pic:nvPicPr>'
                   f'<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                   f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{cy}"/></a:xfrm>'
                   '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
                   '</wp:inline></w:drawing>')
        crpr = ('<w:rPr><w:b/><w:bCs/><w:color w:val="000000" w:themeColor="text1"/><w:sz w:val="20"/>'
                '<w:szCs w:val="20"/></w:rPr>')
        tc = '<w:tc><w:tcPr><w:tcW w:w="8706" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
        tr = '<w:trPr><w:cantSplit/><w:jc w:val="center"/></w:trPr>'
        return ('<w:tbl><w:tblPr><w:tblW w:w="8706" w:type="dxa"/><w:jc w:val="center"/>'
                '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" '
                'w:noVBand="1"/></w:tblPr><w:tblGrid><w:gridCol w:w="8728"/></w:tblGrid>'
                f'<w:tr w14:paraId="{self.para_id()}" w14:textId="77777777">{tr}{tc}'
                f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="BodyText"/><w:keepNext/>'
                '<w:spacing w:after="0"/><w:jc w:val="center"/><w:rPr><w:color w:val="000000" w:themeColor="text1"/></w:rPr>'
                f'</w:pPr><w:r><w:rPr><w:noProof/></w:rPr>{drawing}</w:r></w:p></w:tc></w:tr>'
                f'<w:tr w14:paraId="{self.para_id()}" w14:textId="77777777">{tr}{tc}'
                f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="Figcaption"/>{crpr}</w:pPr>'
                + self._bm(f"<w:r>{crpr}{_t(caption)}</w:r>") + '</w:p>'
                f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="Figcaption"/>'
                '<w:rPr><w:color w:val="000000" w:themeColor="text1"/></w:rPr></w:pPr></w:p></w:tc></w:tr></w:tbl>')

    def section_end(self, header_even, header_default):
        return (f'<w:p w14:paraId="{self.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="ALLtext"/>'
                f'<w:spacing w:line="360" w:lineRule="auto"/><w:ind w:firstLine="0"/><w:rPr>{COLOR}</w:rPr>'
                f'<w:sectPr><w:headerReference w:type="even" r:id="{header_even}"/>'
                f'<w:headerReference w:type="default" r:id="{header_default}"/>'
                '<w:pgSz w:w="11906" w:h="16838" w:code="9"/><w:pgMar w:top="1080" w:right="1699" w:bottom="1699" '
                'w:left="1699" w:header="720" w:footer="1310" w:gutter="0"/><w:cols w:space="425"/>'
                '<w:docGrid w:type="linesAndChars" w:linePitch="383" w:charSpace="1861"/></w:sectPr></w:pPr></w:p>')


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])
