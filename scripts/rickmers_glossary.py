#!/usr/bin/env python3
"""Turn the Rickmers-Linie "Chartering & Shipping Terms" PDF into a TSV glossary.

The PDF is a two-column table (ABBREVIATION | MEANING) whose definitions wrap over
several lines, so the physical layout desynchronises the columns. pdftotext's -raw
mode keeps the content-stream order instead, which puts each term and the first line
of its meaning on one line and the rest on following lines - that is what we parse.

    python rickmers_glossary.py                     # glossaries/sources/*.pdf -> glossaries/rickmers_glossary.tsv
    python rickmers_glossary.py --pdf x.pdf --out y.tsv
    python rickmers_glossary.py --text extracted.txt   # skip pdftotext
    python rickmers_glossary.py --report            # show what was dropped / looks odd

Output is term<TAB>meaning, the same shape as shipping_glossary.tsv, with the full
sentence-length explanation on one line (annotate.py shortens it when it expands a
term inline, and keeps the full text for the per-message glossary).
"""
import argparse, pathlib, re, shutil, subprocess, sys

GLOSSARIES = pathlib.Path(__file__).resolve().parent.parent / "glossaries"
DEFAULT_PDF = GLOSSARIES / "sources" / "rickmers_terms_and_definitions.pdf"

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# Page furniture that repeats on all 76 pages, plus the A/B/C... section markers.
JUNK = re.compile(
    r"^\s*(\d{1,3}|[A-Z](-[A-Z])?|ABBREVIATION\s+MEANING|>>\s*Terms\s*&\s*Definitions.*"
    r"|.{0,3}\s*by Kevin Stephens.*|www\.rickmers-linie\.com|Glossary|Hamburg|Rickmers-Linie)\s*$")

# A term token: all upper case, no lower-case letters at all. Digits, slashes,
# brackets and the odd apostrophe do appear ("DRP-I", "(ZIP)", "B/L", "F.I.O.").
TERM_TOKEN = re.compile(r"^[A-Z0-9(][A-Z0-9&/.,'\u2019()\-+%]*$")
HAS_LOWER = re.compile(r"[a-z]")


def extract_text(pdf):
    """pdftotext -raw: content-stream order, which is what keeps the pairs together."""
    exe = shutil.which("pdftotext")
    if not exe:
        sys.exit("pdftotext not found - install poppler/xpdf, or pass --text with "
                 "pre-extracted output of `pdftotext -raw -nopgbrk`")
    done = subprocess.run([exe, "-raw", "-nopgbrk", str(pdf), "-"],
                          capture_output=True)
    if done.returncode:
        sys.exit(done.stderr.decode("utf-8", "replace").strip() or "pdftotext failed")
    return done.stdout.decode("utf-8", "replace")


def split_term(line):
    """"AAOSA Always Afloat or Safe Aground" -> ("AAOSA", "Always Afloat or ...").

    Returns (term, rest) where rest may be "" when the whole line is a term that
    carries its meaning on the next line, or (None, line) when the line is a
    continuation of the meaning above.
    """
    tokens = line.split()
    if not tokens:
        return None, line
    head = []
    for i, tok in enumerate(tokens):
        if HAS_LOWER.search(tok) or not TERM_TOKEN.match(tok):
            break
        head.append(tok)
    else:
        i = len(tokens)                       # every token was upper case
    # A meaning never starts a line with an abbreviation-looking word in this
    # document, but a wrapped sentence can start with one ("DRP-I, for the ...").
    # "ADVICE NOTE A written piece of ..." - the article belongs to the meaning,
    # not to the term, and single upper-case letters are never terms here.
    while len(head) > 1 and head[-1] in ("A", "I"):
        head.pop()
        i -= 1
    if not head or len(head) > 8 or head[-1].endswith(","):
        return None, line
    if all(tok.isdigit() for tok in head) or (len(head) == 1 and len(head[0]) == 1):
        return None, line               # "40 foot position." is a wrapped line
    return " ".join(head), " ".join(tokens[i:])


def join(meaning, line):
    """Append a wrapped line, undoing the PDF's end-of-line hyphenation."""
    if not meaning:
        return line
    if re.search(r"[a-z]-$", meaning) and line[:1].islower():
        return meaning[:-1] + line            # "transportati-" + "on"
    return meaning + " " + line


def parse(text):
    entries, order = {}, []
    term, meaning = None, ""

    # the PDF hyphenates across the column width in both columns: "CLASSIFICA- TION"
    dehyphen = lambda s: re.sub(r"(?<=[A-Za-z])-\s+(?=[a-z])", "", s)

    def flush():
        if term and meaning:
            key = dehyphen(re.sub(r"(?<=[A-Z])-\s+(?=[A-Z])", "", term))
            if key not in entries:
                order.append(key)
            entries[key] = dehyphen(re.sub(r"\s+", " ", meaning)).strip()

    for raw in text.splitlines():
        line = raw.strip()
        if not line or JUNK.match(line):
            continue
        head, rest = split_term(line)
        if head is None:                      # continuation of the current meaning
            if term:
                meaning = join(meaning, line)
            continue
        if not rest and term and not meaning:
            term = f"{term} {head}"           # term itself wrapped over two lines
            continue
        flush()
        term, meaning = head, rest
    flush()
    return [(t, entries[t]) for t in order]


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--pdf", default=str(DEFAULT_PDF))
    ap.add_argument("--text", help="use this pdftotext -raw output instead of the PDF")
    ap.add_argument("--out", default=str(GLOSSARIES / "rickmers_glossary.tsv"))
    ap.add_argument("--report", action="store_true", help="print entries worth eyeballing")
    a = ap.parse_args()

    if a.text:
        text = pathlib.Path(a.text).read_text(encoding="utf-8", errors="replace")
    else:
        pdf = pathlib.Path(a.pdf)
        if not pdf.exists():
            sys.exit(f"PDF not found: {pdf}  (pass --pdf PATH)")
        text = extract_text(pdf)

    # the PDF uses a broken encoding for the copyright sign and curly quotes
    text = text.replace("\ufffd", "\u00a9")
    rows = parse(text)
    if not rows:
        sys.exit("no term/meaning pairs found - check the extracted text")

    out = pathlib.Path(a.out)
    with out.open("w", encoding="utf-8", newline="") as f:
        f.write("term\tmeaning\n")
        for term, meaning in rows:
            f.write(f"{term}\t{meaning}\n")
    print(f"{len(rows)} terms -> {out.name}", file=sys.stderr)

    if a.report:
        print("\n-- meanings that look like they started mid-sentence --")
        for t, m in rows:
            if m[:1].islower() or len(m) < 3:
                print(f"  {t}\t{m[:90]}")
        print("\n-- longest terms --")
        for t, m in sorted(rows, key=lambda r: -len(r[0]))[:15]:
            print(f"  {t}\t{m[:70]}")


if __name__ == "__main__":
    main()
