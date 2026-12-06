"""Structural checks of a .docx (no lxml needed) + word counts per chapter."""

import re
import sys
import zipfile
from collections import Counter
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def check(path):
    z = zipfile.ZipFile(path)
    names = set(z.namelist())
    problems = []
    for n in names:
        if n.endswith(".xml") or n.endswith(".rels"):
            try:
                ET.fromstring(z.read(n))
            except ET.ParseError as e:
                problems.append(f"XML error in {n}: {e}")
    rels = z.read("word/_rels/document.xml.rels").decode()
    for rid, target, mode in re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"( TargetMode="External")?', rels):
        if not mode and "word/" + target not in names:
            problems.append(f"missing part {target} ({rid})")
    doc = z.read("word/document.xml").decode()
    used = set(re.findall(r'r:(?:id|embed)="(rId\d+)"', doc))
    defined = set(re.findall(r'Id="(rId\d+)"', rels))
    for rid in used - defined:
        problems.append(f"relationship {rid} used but not defined")
    for kind, pat in (("docPr id", r'<wp:docPr id="(\d+)"'), ("bookmark id", r'<w:bookmarkStart w:id="(\d+)"'),
                      ("bookmark name", r'<w:bookmarkStart w:id="\d+" w:name="([^"]+)"')):
        dup = [k for k, c in Counter(re.findall(pat, doc)).items() if c > 1]
        if dup:
            problems.append(f"duplicate {kind}: {dup[:5]}")
    ct = z.read("[Content_Types].xml").decode()
    for n in names:
        if n.startswith("word/header") and f'PartName="/{n}"' not in ct:
            problems.append(f"no content type for {n}")
    # field begin/end balance
    if doc.count('w:fldCharType="begin"') != doc.count('w:fldCharType="end"'):
        problems.append("unbalanced field begin/end")
    return problems


def paragraphs(path):
    root = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    body = root.find(W + "body")
    out = []
    in_tbl = set()
    for t in body.iter(W + "tbl"):
        for q in t.iter(W + "p"):
            in_tbl.add(id(q))
    for el in body.iter():
        if el.tag == W + "p":
            st = el.find(f"{W}pPr/{W}pStyle")
            style = st.get(W + "val") if st is not None else ""
            txt = []
            skip = 0
            for r in el.iter():
                if r.tag == W + "fldChar":
                    t = r.get(W + "fldCharType")
                    skip = 1 if t == "begin" else (0 if t == "separate" else skip)
                elif r.tag == W + "t" and not skip:
                    txt.append(r.text or "")
            out.append((style, "".join(txt), id(el) in in_tbl))
    return out


def word_counts(path):
    paras = paragraphs(path)
    chapters, current, abstract = {}, None, 0
    in_abstract = False
    for style, text, in_table in paras:
        if style == "H1":
            m = re.match(r"\s*Chapter\s*(\d)", text)
            current = f"Chapter {m.group(1)}" if m else None
            in_abstract = text.strip() == "Abstract"
            continue
        if in_abstract:
            abstract += len(text.split())
        if current:
            kind = ("captions" if style in ("TableCaption0", "Figcaption") else "tables" if in_table else "text")
            key = (current, kind)
            chapters[key] = chapters.get(key, 0) + len(text.split())
    return chapters, abstract


if __name__ == "__main__":
    p = sys.argv[1]
    probs = check(p)
    print("structure:", "OK" if not probs else probs)
    counts, abstract = word_counts(p)
    print("abstract words:", abstract)
    total = total_all = 0
    for ch in sorted({k[0] for k in counts}):
        t, tb, c = (counts.get((ch, k), 0) for k in ("text", "tables", "captions"))
        total += t
        total_all += t + tb + c
        print(f"{ch}: {t} words of text (+ {tb} in tables/figures, + {c} in captions)")
    print("Chapters total, text only:", total, "| with tables and captions:", total_all)
