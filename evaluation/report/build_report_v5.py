"""
Build the next version of the IAMS report from v4 (v4 is never changed).

- inserts Chapter 5 and Chapter 6 (evaluation/report/report_content.py)
  after Chapter 4, each in its own section with its own page header
- updates Section 1.7 and the last sentence of Section 4.4
- adds the new abbreviations and references (and their Word sources)
- copies the charts from evaluation/figures

    .venv\\Scripts\\python.exe -m evaluation.report.build_report_v5 [--out NAME.docx]

Afterwards update the Table of Contents, List of Figures and List of Tables
in Word (right-click each one > Update Field > Update entire table).
"""

import argparse
import re
import shutil
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.report.docx_builder import Builder  # noqa: E402
from evaluation.report import report_content as content  # noqa: E402

REPORT_DIR = Path(r"C:\Users\S3dalla\Desktop\Grad Proj")
V4 = REPORT_DIR / "CH4_P3_IAMS_Report_Final_Version_v4.docx"
FIG = ROOT / "evaluation" / "figures"

S17_OLD = "Chapter 4 presents the design, implementation, and testing of the system."
S17_NEW = ("Chapter 4 presents the design, implementation, and testing of the system. Chapter 5 reports and "
           "discusses the results of the evaluation tests, the goals achieved, the limitations and future work, "
           "and the social, ethical, legal and professional issues. Chapter 6 concludes the report with a summary "
           "of the work and its main contributions and findings.")
S44_OLD = "The application works as a modular system, but its recognition reliability still needs controlled testing before real deployment."
S44_NEW = ("The application works as a modular system. Its recognition accuracy, liveness checks, speed and "
           "attendance rules are evaluated with controlled tests in Chapter 5.")

ABBREVIATIONS = [("DET", "Detection Error Trade-off"), ("EER", "Equal Error Rate"),
                 ("FAR", "False Acceptance Rate"), ("FRR", "False Rejection Rate"),
                 ("LFW", "Labeled Faces in the Wild")]

ACCESSED = " (Accessed: 28 November 2026)."
# (tag, key shown above the entry, [(text, italic)], url or None, source XML)
REFERENCES = [
    ("ACM18", "(ACM, 2018)",
     [("Association for Computing Machinery (ACM) (2018) ", False), ("ACM Code of Ethics and Professional Conduct", True),
      (". New York: ACM. Available at: ", False)], "https://www.acm.org/code-of-ethics",
     "<b:SourceType>DocumentFromInternetSite</b:SourceType><b:Author><b:Author><b:Corporate>ACM</b:Corporate></b:Author></b:Author>"
     "<b:Title>ACM Code of Ethics and Professional Conduct</b:Title><b:Year>2018</b:Year>"
     "<b:URL>https://www.acm.org/code-of-ethics</b:URL>"),
    ("Egy20", "(Arab Republic of Egypt, 2020)",
     [("Arab Republic of Egypt (2020) ", False), ("Law No. 151 of 2020 on the Protection of Personal Data", True),
      (". Official Gazette, 15 July 2020.", False)], None,
     "<b:SourceType>Misc</b:SourceType><b:Author><b:Author><b:Corporate>Arab Republic of Egypt</b:Corporate></b:Author></b:Author>"
     "<b:Title>Law No. 151 of 2020 on the Protection of Personal Data</b:Title><b:Year>2020</b:Year>"
     "<b:PublicationTitle>Official Gazette</b:PublicationTitle>"),
    ("Gro19", "(Grother, et al., 2019)",
     [("Grother, P., Ngan, M. and Hanaoka, K. (2019) ", False),
      ("Face Recognition Vendor Test (FRVT) Part 3: Demographic Effects", True),
      (". NISTIR 8280. Gaithersburg, MD: National Institute of Standards and Technology. Available at: ", False)],
     "https://doi.org/10.6028/NIST.IR.8280",
     "<b:SourceType>Report</b:SourceType><b:Author><b:Author><b:NameList><b:Person><b:Last>Grother</b:Last><b:First>P.</b:First></b:Person>"
     "<b:Person><b:Last>Ngan</b:Last><b:First>M.</b:First></b:Person><b:Person><b:Last>Hanaoka</b:Last><b:First>K.</b:First></b:Person>"
     "</b:NameList></b:Author></b:Author><b:Title>Face Recognition Vendor Test (FRVT) Part 3: Demographic Effects</b:Title>"
     "<b:Year>2019</b:Year><b:Publisher>National Institute of Standards and Technology</b:Publisher><b:DOI>10.6028/NIST.IR.8280</b:DOI>"),
    ("Hua07", "(Huang, et al., 2007)",
     [("Huang, G.B., Ramesh, M., Berg, T. and Learned-Miller, E. (2007) ", False),
      ("Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments", True),
      (". Technical Report 07-49. Amherst: University of Massachusetts. Available at: ", False)],
     "https://people.cs.umass.edu/~elm/papers/lfw.pdf",
     "<b:SourceType>Report</b:SourceType><b:Author><b:Author><b:NameList><b:Person><b:Last>Huang</b:Last><b:First>G.B.</b:First></b:Person>"
     "<b:Person><b:Last>Ramesh</b:Last><b:First>M.</b:First></b:Person><b:Person><b:Last>Berg</b:Last><b:First>T.</b:First></b:Person>"
     "<b:Person><b:Last>Learned-Miller</b:Last><b:First>E.</b:First></b:Person></b:NameList></b:Author></b:Author>"
     "<b:Title>Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments</b:Title>"
     "<b:Year>2007</b:Year><b:Publisher>University of Massachusetts</b:Publisher><b:URL>https://people.cs.umass.edu/~elm/papers/lfw.pdf</b:URL>"),
    ("ISO17", "(ISO/IEC, 2017)",
     [("ISO/IEC (2017) ", False),
      ("ISO/IEC 30107-3:2017 Information technology — Biometric presentation attack detection — Part 3: Testing and reporting", True),
      (". Geneva: International Organization for Standardization.", False)], None,
     "<b:SourceType>Misc</b:SourceType><b:Author><b:Author><b:Corporate>ISO/IEC</b:Corporate></b:Author></b:Author>"
     "<b:Title>ISO/IEC 30107-3:2017 Information technology — Biometric presentation attack detection — Part 3: Testing and reporting</b:Title>"
     "<b:Year>2017</b:Year><b:Publisher>International Organization for Standardization</b:Publisher>"),
    ("Min20", "(Minivision, 2020)",
     [("Minivision (2020) ", False), ("Silent-Face-Anti-Spoofing", True), (" [Source code]. GitHub. Available at: ", False)],
     "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing",
     "<b:SourceType>DocumentFromInternetSite</b:SourceType><b:Author><b:Author><b:Corporate>Minivision</b:Corporate></b:Author></b:Author>"
     "<b:Title>Silent-Face-Anti-Spoofing</b:Title><b:Year>2020</b:Year>"
     "<b:URL>https://github.com/minivision-ai/Silent-Face-Anti-Spoofing</b:URL>"),
    ("Wu23", "(Wu, et al., 2023)",
     [("Wu, W., Peng, H. and Yu, S. (2023) 'YuNet: A tiny millisecond-level face detector', ", False),
      ("Machine Intelligence Research", True), (", 20(5), pp. 656–665. Available at: ", False)],
     "https://doi.org/10.1007/s11633-023-1423-y",
     "<b:SourceType>JournalArticle</b:SourceType><b:Author><b:Author><b:NameList><b:Person><b:Last>Wu</b:Last><b:First>W.</b:First></b:Person>"
     "<b:Person><b:Last>Peng</b:Last><b:First>H.</b:First></b:Person><b:Person><b:Last>Yu</b:Last><b:First>S.</b:First></b:Person>"
     "</b:NameList></b:Author></b:Author><b:Title>YuNet: A tiny millisecond-level face detector</b:Title><b:Year>2023</b:Year>"
     "<b:JournalName>Machine Intelligence Research</b:JournalName><b:Volume>20</b:Volume><b:Issue>5</b:Issue>"
     "<b:Pages>656–665</b:Pages><b:DOI>10.1007/s11633-023-1423-y</b:DOI>"),
    ("Zho21", "(Zhong, et al., 2021)",
     [("Zhong, Y., Deng, W., Hu, J., Zhao, D., Li, X. and Wen, D. (2021) 'SFace: Sigmoid-constrained hypersphere loss "
       "for robust face recognition', ", False), ("IEEE Transactions on Image Processing", True),
      (", 30, pp. 2587–2598. Available at: ", False)], "https://doi.org/10.1109/TIP.2020.3048632",
     "<b:SourceType>JournalArticle</b:SourceType><b:Author><b:Author><b:NameList><b:Person><b:Last>Zhong</b:Last><b:First>Y.</b:First></b:Person>"
     "<b:Person><b:Last>Deng</b:Last><b:First>W.</b:First></b:Person><b:Person><b:Last>Hu</b:Last><b:First>J.</b:First></b:Person>"
     "<b:Person><b:Last>Zhao</b:Last><b:First>D.</b:First></b:Person><b:Person><b:Last>Li</b:Last><b:First>X.</b:First></b:Person>"
     "<b:Person><b:Last>Wen</b:Last><b:First>D.</b:First></b:Person></b:NameList></b:Author></b:Author>"
     "<b:Title>SFace: Sigmoid-constrained hypersphere loss for robust face recognition</b:Title><b:Year>2021</b:Year>"
     "<b:JournalName>IEEE Transactions on Image Processing</b:JournalName><b:Volume>30</b:Volume>"
     "<b:Pages>2587–2598</b:Pages><b:DOI>10.1109/TIP.2020.3048632</b:DOI>"),
]

RPR_BIB = ('<w:rFonts w:asciiTheme="majorBidi" w:hAnsiTheme="majorBidi" w:cstheme="majorBidi"/>{x}'
           '<w:noProof w:val="0"/><w:sz w:val="20"/><w:szCs w:val="20"/>')


def bib_pair(b, tag, key, parts, rel_id, url):
    r_key = "<w:rPr>" + RPR_BIB.format(x="<w:b/><w:bCs/>") + "</w:rPr>"
    key_p = (f'<w:p w14:paraId="{b.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="EndNoteBibliography"/>'
             f'<w:keepNext/><w:bidi w:val="0"/><w:spacing w:after="60"/><w:jc w:val="left"/>'
             f'<w:rPr>{RPR_BIB.format(x="")}</w:rPr></w:pPr>'
             f'<w:sdt><w:sdtPr><w:id w:val="{b.uid()}"/><w:citation/></w:sdtPr><w:sdtContent>'
             f'<w:r>{r_key}<w:fldChar w:fldCharType="begin"/></w:r>'
             f'<w:r>{r_key}<w:instrText xml:space="preserve"> CITATION {tag} \\l 1033 </w:instrText></w:r>'
             f'<w:r>{r_key}<w:fldChar w:fldCharType="separate"/></w:r>'
             f'<w:r>{r_key}<w:t>{escape(key)}</w:t></w:r><w:r>{r_key}<w:fldChar w:fldCharType="end"/></w:r>'
             '</w:sdtContent></w:sdt></w:p>')
    runs = ""
    for text, italic in parts:
        x = "<w:i/><w:iCs/>" if italic else ""
        runs += f'<w:r><w:rPr>{RPR_BIB.format(x=x)}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'
    if url:
        runs += (f'<w:hyperlink r:id="{rel_id}" w:history="1"><w:r><w:rPr><w:rStyle w:val="Hyperlink"/>'
                 f'{RPR_BIB.format(x="")}</w:rPr><w:t>{escape(url)}</w:t></w:r></w:hyperlink>'
                 f'<w:r><w:rPr>{RPR_BIB.format(x="")}</w:rPr><w:t xml:space="preserve">{ACCESSED}</w:t></w:r>')
    ref_p = (f'<w:p w14:paraId="{b.para_id()}" w14:textId="77777777"><w:pPr><w:pStyle w:val="EndNoteBibliography"/>'
             f'<w:bidi w:val="0"/><w:spacing w:after="120"/><w:ind w:left="274" w:hanging="274"/><w:jc w:val="left"/>'
             f'<w:rPr>{RPR_BIB.format(x="")}</w:rPr></w:pPr>{runs}</w:p>')
    return key_p + ref_p


def surname(entry_text):
    return re.sub(r"[^a-z]", "", entry_text.lower().replace("ć", "c").replace("č", "c"))


def main(out_name):
    out = REPORT_DIR / out_name
    if out.resolve() == V4.resolve():
        raise SystemExit("Refusing to overwrite v4")
    work = Path(tempfile.mkdtemp(prefix="iams_v5_"))
    zipfile.ZipFile(V4).extractall(work)
    doc_p = work / "word" / "document.xml"
    rels_p = work / "word" / "_rels" / "document.xml.rels"
    ct_p = work / "[Content_Types].xml"
    doc = doc_p.read_text(encoding="utf-8")
    rels = rels_p.read_text(encoding="utf-8")
    ct = ct_p.read_text(encoding="utf-8")

    used = {int(i) for i in re.findall(r'Id="rId(\d+)"', rels)}
    nxt = [max(used) + 1]

    def new_rel(rtype, target, external=False):
        rid = f"rId{nxt[0]}"
        nxt[0] += 1
        mode = ' TargetMode="External"' if external else ""
        nonlocal rels
        rels = rels.replace("</Relationships>",
                            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                            f'relationships/{rtype}" Target="{escape(target)}"{mode}/></Relationships>')
        return rid

    # ---- 1.7 and 4.4 ------------------------------------------------------------------------
    assert doc.count(S17_OLD) == 1 and doc.count(S44_OLD) == 1, "1.7 / 4.4 text not found"
    doc = doc.replace(S17_OLD, escape(S17_NEW)).replace(S44_OLD, escape(S44_NEW))

    # ---- headers for the two new sections ------------------------------------------------------
    def make_header(src, dst, chapter, title):
        h = (work / "word" / src).read_text(encoding="utf-8")
        h = h.replace("Chapter 4", chapter).replace("Design, Implementation, and Testing", title)
        h = re.sub(r'w14:paraId="[0-9A-F]{8}"', lambda m: f'w14:paraId="{uuid.uuid4().hex[:8].upper()}"', h)
        (work / "word" / dst).write_text(h, encoding="utf-8")
        nonlocal ct
        ct = ct.replace("</Types>", f'<Override PartName="/word/{dst}" ContentType="application/vnd.openxmlformats-'
                                    'officedocument.wordprocessingml.header+xml"/></Types>')
        return new_rel("header", dst)

    assert "Design, Implementation, and Testing" in (work / "word" / "header25.xml").read_text(encoding="utf-8")
    h5e = make_header("header24.xml", "header31.xml", "Chapter 5", "Results and Discussion")
    h5d = make_header("header25.xml", "header32.xml", "Chapter 5", "Results and Discussion")
    h6e = make_header("header24.xml", "header33.xml", "Chapter 6", "Conclusions")
    h6d = make_header("header25.xml", "header34.xml", "Chapter 6", "Conclusions")

    # ---- figures -----------------------------------------------------------------------------------
    b = Builder(content.CITATIONS)
    media_n = [100]

    def fig(name, caption):
        path = FIG / name
        if not path.exists():
            return b.p(f"[PENDING – figure {name} not created yet]")
        media_n[0] += 1
        target = f"media/image{media_n[0]}.png"
        shutil.copy(path, work / "word" / target)
        return b.figure(new_rel("image", target), path, caption)

    ch5 = content.chapter5(b, fig)
    ch6 = content.chapter6(b)
    insert = ch5 + b.section_end(h5e, h5d) + ch6 + b.section_end(h6e, h6d)

    # after the paragraph that ends the Chapter 4 section (header rId52/rId53)
    m = re.search(r'<w:headerReference w:type="even" r:id="rId52"/><w:headerReference w:type="default" r:id="rId53"/>', doc)
    assert m, "end of Chapter 4 section not found"
    end_p = doc.index("</w:p>", m.end()) + len("</w:p>")
    doc = doc[:end_p] + insert + doc[end_p:]

    # ---- abbreviations -------------------------------------------------------------------------------
    t0 = doc.index(">Abbreviations<")
    tbl_s = doc.index("<w:tbl>", t0)
    tbl_e = doc.index("</w:tbl>", tbl_s)
    table = doc[tbl_s:tbl_e]
    rows = re.findall(r"<w:tr [^>]*>.*?</w:tr>", table, re.S)
    template = next(r for r in rows if ">CPU<" in r)
    texts = lambda r: re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", r)  # noqa: E731
    for abbr, meaning in ABBREVIATIONS:
        new_row = template.replace(">CPU<", f">{abbr}<").replace(">Central Processing Unit<", f">{escape(meaning)}<")
        new_row = re.sub(r'w14:paraId="[0-9A-F]{8}"', lambda _: f'w14:paraId="{b.para_id()}"', new_row)
        rows_now = re.findall(r"<w:tr [^>]*>.*?</w:tr>", doc[tbl_s:doc.index("</w:tbl>", tbl_s)], re.S)
        after = [r for r in rows_now if texts(r) and texts(r)[0] < abbr and "".join(texts(r)[:1]).isupper()]
        anchor = after[-1]
        pos = doc.index(anchor, tbl_s) + len(anchor)
        doc = doc[:pos] + new_row + doc[pos:]

    # ---- references ----------------------------------------------------------------------------------
    bib_s = doc.index("<w:bibliography/>")
    depth, bib_e = 1, None
    for mm in re.finditer(r"<(/?)w:sdt>", doc[bib_s:]):
        depth += -1 if mm.group(1) else 1
        if depth == 0:
            bib_e = bib_s + mm.start()
            break
    paras = [(mm.start(), mm.end()) for mm in re.finditer(r"<w:p [^>]*>.*?</w:p>", doc[bib_s:bib_e], re.S)]
    entries = []   # (sort key, start of its key paragraph)
    for i in range(0, len(paras) - 1, 2):
        ref_text = re.sub(r"<[^>]+>", "", re.sub(r"<w:instrText[^>]*>.*?</w:instrText>", "",
                                                   doc[bib_s + paras[i + 1][0]:bib_s + paras[i + 1][1]], flags=re.S))
        entries.append((surname(ref_text), bib_s + paras[i][0]))
    last_end = bib_s + paras[-1][1]
    # the BIBLIOGRAPHY field ends in the last paragraph; move its end mark to the very end
    end_mark = "<w:r><w:fldChar w:fldCharType=\"end\"/></w:r></w:p>"
    last_para = doc[bib_s + paras[-1][0]:last_end]
    assert last_para.endswith(end_mark)
    inserts = []
    for tag, key, parts, url, src in REFERENCES:
        rid = new_rel("hyperlink", url, external=True) if url else None
        xml = bib_pair(b, tag, key, parts, rid, url)
        k = surname(parts[0][0])
        before = [pos for s_key, pos in entries if s_key > k]
        inserts.append((before[0] if before else None, xml))
    tail = [x for pos, x in inserts if pos is None]
    # remove the end mark from the old last paragraph, add it to the very last paragraph later
    if tail:
        doc = doc[:last_end - len(end_mark)] + "</w:p>" + doc[last_end:]
        last_end -= len(end_mark) - len("</w:p>")
        tail_xml = "".join(tail)
        tail_xml = tail_xml[:-len("</w:p>")] + end_mark
        doc = doc[:last_end] + tail_xml + doc[last_end:]
    for pos, xml in sorted([(p, x) for p, x in inserts if p is not None], key=lambda t: -t[0]):
        doc = doc[:pos] + xml + doc[pos:]

    # ---- Word sources (customXml) ---------------------------------------------------------------------
    cx = work / "customXml" / "item1.xml"
    src_xml = cx.read_text(encoding="utf-8")
    for tag, _, _, _, src in REFERENCES:
        if f"<b:Tag>{tag}</b:Tag>" in src_xml:
            continue
        guid = "{" + str(uuid.uuid4()).upper() + "}"
        src_xml = src_xml.replace("</b:Sources>", f"<b:Source><b:Tag>{tag}</b:Tag>{src}<b:Guid>{guid}</b:Guid>"
                                                  "<b:LCID>en-GB</b:LCID></b:Source></b:Sources>")
    cx.write_text(src_xml, encoding="utf-8")

    doc_p.write_text(doc, encoding="utf-8")
    rels_p.write_text(rels, encoding="utf-8")
    ct_p.write_text(ct, encoding="utf-8")
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(work.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())
    shutil.rmtree(work, ignore_errors=True)
    print("written", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="CH4_P3_IAMS_Report_Final_Version_v5_DRAFT.docx")
    main(ap.parse_args().out)
