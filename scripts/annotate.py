#!/usr/bin/env python3
"""Expand shipping abbreviations inline and attach the terms' full explanations.

Two layers, from three sources:

  inline   "Abt 26000 mt" -> "Abt (about) 26000 mt (metric tonnes)".
           Short expansions only, so the message still reads like a message.
  glossary A per-message list of every domain term found, with the full
           sentence-length explanation from the Rickmers-Linie glossary.
           Written as a "glossary" column by --tsv-out/--csv-out, printed under
           the message by --id/--file/stdin, and rendered by tsv_viewer.py.

Sources, read from ../glossaries/:
  shipping_glossary.tsv   hand-written term<TAB>meaning
  baltic_glossary.tsv     exported from the Baltic Exchange page
  rickmers_glossary.tsv   built by rickmers_glossary.py from the Rickmers PDF
Later files win on conflicts; --glossary files win over all of them. A glossary
page saved from the browser (.html) is accepted directly.

The Rickmers file is a dictionary, not an abbreviation list - it defines "PORT",
"CARGO" and "FOR" (Free On Rail) too. Expanding those inline would wreck the
text, so a Rickmers entry is only used inline when its meaning actually spells
the term out ("SOC" -> "Shipper Owned Container"); the rest stay in the glossary
layer, where a definition beside the message is useful rather than noisy.

Usage
  python annotate.py --id <message-id>           one message to the terminal
  python annotate.py --file note.txt             any text file
  echo "abt 30000mt shinc" | python annotate.py  stdin
  python annotate.py --tsv-out ../output/example_data_llm_annotated.tsv
                                                 whole dataset, feed to tsv_viewer.py
  python annotate.py --csv-out ../output/example_data_llm_annotated.csv
                                                 whole dataset as ';' CSV
  python annotate.py --define lthh               look a term up

Options
  --data PATH        source TSV           (default ../data/example_data_llm.tsv)
  --every            annotate every hit, not just the first per message
  --unknown          list abbreviation-shaped words missing from the glossaries
  --no-glossary      skip the glossary layer entirely
  --glossary-limit N most terms listed per message   (default 25, 0 = no limit)
  --generic-cutoff F drop dictionary words seen in more than this share of the
                     messages - they carry no information  (default 0.33)
"""
import argparse, csv, html, pathlib, re, sys, unicodedata
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
GLOSSARIES = ROOT / "glossaries"
csv.field_size_limit(10**9)

for stream in (sys.stdout, sys.stderr):   # Windows consoles default to cp1252
    try:
        stream.reconfigure(encoding="utf-8")
    except AttributeError:
        pass


def norm(s):
    """Upper-case key with accents stripped, so Turkish "İMO" still finds "IMO"."""
    stripped = unicodedata.normalize("NFKD", s)
    return "".join(c for c in stripped if not unicodedata.combining(c)).upper()


# ---------------------------------------------------------------- glossary ---
def load_glossary(paths):
    """Merge glossary files into {UPPERCASE TERM: meaning}."""
    terms = {}
    for path in paths:
        path = pathlib.Path(path)
        if not path.exists():
            sys.exit(f"glossary not found: {path}")
        if path.suffix.lower() in (".html", ".htm"):
            terms.update(parse_saved_html(path.read_text(encoding="utf-8", errors="replace")))
        else:
            with path.open(encoding="utf-8", newline="") as f:
                for row in csv.reader(f, delimiter="\t"):
                    if len(row) >= 2 and row[0].strip().lower() != "term":
                        terms[norm(row[0].strip())] = row[1].strip()
    return terms


def parse_saved_html(doc):
    """Pull term/definition pairs out of a glossary page saved from the browser.

    Handles the two shapes such pages use: definition lists (<dt>/<dd>) and
    two-column tables. Falls back to "TERM - definition" lines in the text.
    """
    text = lambda s: html.unescape(re.sub(r"<[^>]+>", " ", s))
    clean = lambda s: re.sub(r"\s+", " ", text(s)).strip(" \t-–—:")
    found = {}

    for t, d in re.findall(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", doc, re.S | re.I):
        if clean(t) and clean(d):
            found[clean(t).upper()] = clean(d)

    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", doc, re.S | re.I):
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S | re.I)
        if len(cells) >= 2 and clean(cells[0]) and clean(cells[1]):
            found[clean(cells[0]).upper()] = clean(cells[1])

    if not found:
        for line in text(doc).splitlines():
            m = re.match(r"\s*([A-Z][A-Z0-9/.\-']{1,14})\s*[-–—:]\s*(\S.{2,120})", line)
            if m:
                found[m.group(1).upper()] = m.group(2).strip()

    # a glossary page is full of navigation junk; keep only abbreviation-shaped keys
    return {k: v for k, v in found.items()
            if re.fullmatch(r"[A-Z0-9/.\-' ]{2,20}", k) and len(v) > 2}


# Most of these mails are written in block capitals, so "is it upper case?" says
# nothing. Screen out ordinary English instead and keep short, odd-looking words.
STOPWORDS = set("""a about all also am an and any are as at back be because been before best but by
can cargo class come could day days deck do does down each even first for from get give go good
grain hatch have he her here him his hold holds how i if in inc into is it its just know like look
make man many may me more most my new no not now of on one only or other our out over own people
port say see seem she should since so some speed still such take than that the their them then there
these they thing think this those time to try two up us use used vessel very want was way we well
what when which who will with work would year years you your""".split())

SMALL_WORDS = {"a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}


# "See Vessel", "or DWAT See Deadweight", "See quay." - a pointer, not a definition.
CROSSREF = re.compile(r"(?:or\s+\S+\s+)?see\s+(?P<to>[^.,;(]{2,40})\s*[.,;]?\s*$", re.I)


def is_expansion(term, meaning):
    """Does `meaning` spell `term` out? "SOC"/"Shipper Owned Container" -> True.

    This is what separates the Rickmers abbreviations, which are safe to drop
    into the running text, from its dictionary entries ("BEAM: the maximum
    breadth of a ship"), which are not. Cross-references ("See Vessel") fail it
    on their own, since the initials then start with the S of "See".
    """
    letters = re.sub(r"[^A-Z]", "", norm(term))
    words = re.findall(r"[A-Za-z]+", meaning)
    if len(letters) < 2 or len(words) < len(letters):
        return False
    if "".join(w[0].upper() for w in words[:len(letters)]) == letters:
        return True
    big = [w for w in words if w.lower() not in SMALL_WORDS]   # "L/C" = Letter of Credit
    return (len(big) >= len(letters)
            and "".join(w[0].upper() for w in big[:len(letters)]) == letters)


def shorten(meaning, limit=60):
    """First sentence of a definition, capped - what goes inline in brackets."""
    text = re.sub(r"\s+", " ", meaning).strip()
    cut = re.match(r"(.{3,}?[.;:])(?:\s|$)", text)
    if cut:
        text = cut.group(1)
    text = text.strip(" .;:")
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def build_layers(curated, rickmers, user):
    """Split the three sources into the inline layer and the explanation layer.

    inline   {TERM: short expansion}  - curated lists, plus the Rickmers entries
                                        that pass is_expansion, plus --glossary
    explain  {TERM: full definition}  - everything, Rickmers wording preferred
    """
    inline = dict(curated)
    for term, meaning in rickmers.items():
        if term in inline or term.lower() in STOPWORDS or " " in term:
            continue
        if len(term) <= 8 and is_expansion(term, meaning):
            inline[term] = shorten(meaning)
    inline.update(user)

    explain = {t: m for t, m in curated.items() if t.lower() not in STOPWORDS}
    for term, meaning in rickmers.items():
        if term.lower() in STOPWORDS:
            continue
        # Rickmers wording is the fuller one and normally wins, but not when it is
        # a bare pointer ("DWT: or DWAT See Deadweight") over a real expansion.
        if term in explain and (CROSSREF.match(meaning) or len(meaning) < len(explain[term])):
            continue
        explain[term] = meaning
    explain.update(user)

    # "TRIP: See Voyage." on its own says nothing; fold the target in where we have it.
    for term, meaning in list(explain.items()):
        ref = CROSSREF.match(meaning)
        target = norm(ref.group("to")) if ref else None
        if target and target != term and target in explain and not CROSSREF.match(explain[target]):
            explain[term] = f"See {target}: {explain[target]}"
    return inline, explain


# ------------------------------------------------------------- annotating ---
# Never annotated: URLs and e-mail addresses, where a "term" is only a coincidence.
SKIP_SRC = r"https?://\S+|www\.\S+|\S+@\S+\.\S+"
# Bracketed text IS annotated - "(TRY UP TO 50.000 TNS DWT)" needs it as much as open
# text does; the "(?! \()" lookahead is what stops us nesting our own output.
# find_unknown wants brackets stripped as well, hence the wider pattern here.
SKIP = re.compile(SKIP_SRC + r"|\([^)]*\)")


def annotate(text, terms, matcher, every=False):
    if not text:
        return text, 0
    seen, hits = set(), 0

    def sub(m):
        nonlocal hits
        if m.lastgroup == "skip" or m.group("term") is None:
            return m.group(0)
        key = norm(m.group(0))
        if key not in terms:            # unicode look-alike the regex folded onto a term
            return m.group(0)
        if not every and key in seen:   # by default expand only the first occurrence
            return m.group(0)
        seen.add(key)
        hits += 1
        return f"{m.group(0)} ({terms[key]})"

    return matcher.sub(sub, text), hits


def build_matcher(terms):
    """One regex over the whole text: skip zones first, then the terms.

    Matching skip zones in the same pass (rather than slicing around them) keeps
    the lookarounds meaningful at every boundary.
    """
    ordered = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    # A bracketed group whose content is one of our own meanings is output from an
    # earlier run - stepping over it keeps re-runs from expanding words inside it.
    inserted = "|".join(re.escape(m) for m in sorted(set(terms.values()), key=len, reverse=True))
    return re.compile(
        # URLs, e-mail addresses and our own previous output are left alone
        rf"(?P<skip>{SKIP_SRC}|\((?:{inserted})\))"
        # no letter before, no letter/digit after -> "blk" is not read as "bl".
        # A digit *before* is allowed on purpose: "30000mt", "5pct" are written glued.
        # " (" after means it is already expanded, so re-running changes nothing.
        rf"|(?<![A-Za-z])(?P<term>{ordered})(?![A-Za-z0-9])(?! \()",
        re.I)


def build_lookup(explain, inserted=()):
    """Matcher for the glossary layer: same word boundaries, multi-word terms too.

    `inserted` is the set of expansions annotate() writes in brackets; skipping
    them keeps a second pass over already-annotated text from listing terms that
    only occur inside our own output.
    """
    ordered = "|".join(re.escape(t) for t in sorted(explain, key=len, reverse=True))
    skip = SKIP_SRC
    if inserted:
        skip += r"|\((?:%s)\)" % "|".join(
            re.escape(m) for m in sorted(set(inserted), key=len, reverse=True))
    return re.compile(rf"(?P<skip>{skip})"
                      rf"|(?<![A-Za-z])(?P<term>{ordered})(?![A-Za-z0-9])", re.I)


def terms_used(text, explain, lookup, drop=frozenset()):
    """Domain terms occurring in one message, in order of first appearance."""
    found = []
    for m in lookup.finditer(text or ""):
        if m.lastgroup == "skip" or m.group("term") is None:
            continue
        key = norm(m.group(0))
        if key in explain and key not in drop and key not in found:
            found.append(key)
    return found


def format_glossary(keys, explain, limit):
    if limit:
        keys = keys[:limit]
    return " | ".join(f"{k} = {explain[k]}" for k in keys)


# A Rickmers entry is a plain dictionary word (rather than an abbreviation) when
# it reads like English. Those are the ones worth suppressing when they turn out
# to be everywhere in the corpus - "CONDITIONS" beside every message is noise.
def is_dictionary_word(term):
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z' ]{3,}", term) and re.search(r"[AEIOU]", norm(term)))


def generic_terms(rows, explain, lookup, cutoff):
    """Terms in more than `cutoff` of the messages that say nothing about any one."""
    if not rows or cutoff <= 0:
        return set()
    seen = Counter()
    for row in rows:
        for key in terms_used(row["text"], explain, lookup):
            seen[key] += 1
    ceiling = cutoff * len(rows)
    return {t for t, n in seen.items() if n > ceiling and is_dictionary_word(t)}


def find_unknown(rows, terms):
    counts = Counter()
    for row in rows:
        body = SKIP.sub(" ", row["text"])
        for word in re.findall(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9/.'-]{1,12}(?![A-Za-z0-9])", body):
            key = word.upper()
            if key in terms or len(key) < 2 or key.lower() in STOPWORDS:
                continue
            # abbreviation-shaped: short, or vowel-less, or a slash compound
            if len(key) <= 6 or "/" in key or not re.search(r"[AEIOU]", key):
                counts[key] += 1
    return counts


def print_terms(text, explain, lookup, limit):
    used = terms_used(text, explain, lookup)
    if not used:
        return
    print("\n--- terms ---")
    for key in (used[:limit] if limit else used):
        print(f"{key}: {explain[key]}")


# --------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "example_data_llm.tsv"))
    ap.add_argument("--glossary", action="append", default=[])
    ap.add_argument("--id")
    ap.add_argument("--file")
    ap.add_argument("--define")
    ap.add_argument("--tsv-out")
    ap.add_argument("--csv-out")
    ap.add_argument("--every", action="store_true")
    ap.add_argument("--unknown", action="store_true")
    ap.add_argument("--no-glossary", dest="glossary_layer", action="store_false")
    ap.add_argument("--glossary-limit", type=int, default=25)
    ap.add_argument("--generic-cutoff", type=float, default=0.33)
    a = ap.parse_args()

    # baltic_glossary.tsv (exported from the Baltic Exchange page) wins over the
    # hand-written list; --glossary files win over both.
    curated = load_glossary([p for p in (GLOSSARIES / "shipping_glossary.tsv",
                                         GLOSSARIES / "baltic_glossary.tsv") if p.exists()])
    rick_file = GLOSSARIES / "rickmers_glossary.tsv"
    rickmers = load_glossary([rick_file]) if rick_file.exists() else {}
    if not rickmers:
        print("rickmers_glossary.tsv missing - run rickmers_glossary.py to build it",
              file=sys.stderr)
    terms, explain = build_layers(curated, rickmers, load_glossary(a.glossary))
    matcher = build_matcher(terms)
    lookup = build_lookup(explain, terms.values()) if a.glossary_layer else None
    print(f"{len(terms)} terms expandable inline, {len(explain)} with an explanation",
          file=sys.stderr)

    if a.define:
        key = norm(a.define)
        hits = [k for k in explain if k == key] or [k for k in explain if key in k]
        if not hits:
            sys.exit(f"no glossary entry for {a.define!r}")
        for k in sorted(hits, key=len)[:20]:
            print(f"{k}\n    {explain[k]}\n")
        return

    # --- plain text in, plain text out -------------------------------------
    if a.file or not (a.id or a.tsv_out or a.csv_out or a.unknown):
        raw = pathlib.Path(a.file).read_text(encoding="utf-8") if a.file else sys.stdin.read()
        print(annotate(raw, terms, matcher, a.every)[0])
        if lookup:
            print_terms(raw, explain, lookup, a.glossary_limit)
        return

    data = pathlib.Path(a.data)
    if not data.exists():
        sys.exit(f"data file not found: {data}  (pass --data PATH)")
    with data.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fields = reader.fieldnames
        rows = list(reader)

    if a.unknown:
        for word, n in find_unknown(rows, terms).most_common(60):
            print(f"{n:5d}  {word}")
        return

    if a.id:
        for row in rows:
            if row["id"].strip('"').startswith(a.id):
                body, hits = annotate(row["text"], terms, matcher, a.every)
                print(f"--- {row['created_by']}  {row['created_at']}  {row['category']} ---\n")
                print(body.strip())
                if lookup:
                    print_terms(row["text"], explain, lookup, a.glossary_limit)
                print(f"\n[{hits} abbreviations expanded]", file=sys.stderr)
                return
        sys.exit(f"no message with id starting {a.id}")

    # Terms this corpus uses in almost every message explain nothing about any
    # single message, so they are worked out once and then left out.
    drop = generic_terms(rows, explain, lookup, a.generic_cutoff) if lookup else set()
    if drop:
        print(f"{len(drop)} terms too common to be informative, dropped from the "
              f"glossary column: {', '.join(sorted(drop)[:12])}"
              f"{' ...' if len(drop) > 12 else ''}", file=sys.stderr)

    total = 0
    for row in rows:
        row["glossary"] = format_glossary(
            terms_used(row["text"], explain, lookup, drop), explain, a.glossary_limit
        ) if lookup else ""
        row["text"], hits = annotate(row["text"], terms, matcher, a.every)
        total += hits

    out_fields = fields + (["glossary"] if lookup and "glossary" not in fields else [])

    if a.tsv_out:                       # same schema in, plus the glossary column
        out = pathlib.Path(a.tsv_out)
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=out_fields, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} messages, {total} expansions -> {out.name}", file=sys.stderr)

    if a.csv_out:                       # flat ';' CSV, one line per message
        out = pathlib.Path(a.csv_out)
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter=";")
            head = ["message_id", "created_at", "category", "from", "text_annotated"]
            w.writerow(head + (["glossary"] if lookup else []))
            for row in rows:
                line = [row["id"].strip('"'), row["created_at"], row["category"],
                        row["created_by"],
                        re.sub(r"[\r\n]+", r"\\n", row["text"]).strip()]
                w.writerow(line + ([row["glossary"]] if lookup else []))
        print(f"{len(rows)} messages, {total} expansions -> {out.name}", file=sys.stderr)


if __name__ == "__main__":
    main()
