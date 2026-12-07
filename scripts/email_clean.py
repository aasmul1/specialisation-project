"""Strip a broker message down to what its author wrote: HTML to text, quoted replies,
sign-off and signature, legal disclaimers and unsubscribe footers removed; e-mail
addresses, URLs and phone numbers masked.

    from email_clean import clean
    text, actions = clean(raw_text)      # actions: set of what was done, for statistics

Heuristics, not a parser - every cut is skipped if it would leave too little, because
the LLM label was made from the whole message (a forward with one line of "FYI" on top
is about the forwarded part).
"""
import html, re

VERSION = 1                     # bump when the rules change; stored next to the output

# a cut only happens if at least this much text stays above it; a reply shorter than
# REPLY_MIN_HEAD ("FYI", "Pls offer on below") is about the quoted message, so that is kept
REPLY_MIN_HEAD = 80
TAIL_MIN_HEAD = 40              # for signature and disclaimer cuts
SIGNATURE_MAX = 2000            # a sign-off is only cut if at most this much follows it

URL = re.compile(r"\[?(?:https?://|www\.)[^\s\]>]+\]?", re.I)
# possessive ++ (Python 3.11): no backtracking, else a long base64 run takes minutes
EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]++@[\w-]++(?:\.[\w-]++)+")
# international numbers (+47 / 0047 ...) and numbers after a tel/mob/phone label;
# bare digit runs are left alone, they are DWT, sizes and dates in this domain
PHONE = re.compile(r"(?<![\w+])(?:\+|00)\d{1,3}[\s.-]?(?:\(?\d+\)?[\s.-]?){2,}\d"
                   r"|\b(?:tel|telephone|phone|mob|mobile|cell|direct|office)\b\.?\s*[:.]?\s*\(?\d[\d\s().-]{6,}\d",
                   re.I)

HTML_HINT = re.compile(r"<(?:html|body|div|table|br|p|span|td)[\s>/]", re.I)
HTML_DROP = re.compile(r"<(script|style|head)\b.*?</\1\s*>|<!--.*?-->", re.I | re.S)
HTML_BREAK = re.compile(r"<\s*(?:br|/p|/div|/tr|/li|/h\d|p|div|tr|li)\b[^>]*>", re.I)
HTML_CELL = re.compile(r"<\s*/t[dh]\s*>", re.I)
HTML_TAG = re.compile(r"<[^>]+>")

# start of a quoted earlier message. A bare From:/To: pair is not enough - cargo
# orders have those - so the header needs a Sent:/Date: line under it
REPLY = re.compile(
    r"^[ \t>]*(?:-{2,}\s*(?:original message|opprinnelig melding|forwarded message|videresendt melding)"
    r"|_{10,}[ \t]*\n\s*(?:from|fra)\s*:"
    r"|(?:from|fra|von|de)\s*:.+\n(?:.*\n){0,3}?[ \t>]*(?:sent|sendt|date|dato|gesendt|envoyé)\s*:"
    r"|on .{5,120}\bwrote:[ \t]*$"
    r"|den .{5,120}\bskrev:[ \t]*$)",
    re.I | re.M)
# a line that is only a sign-off ("Best regards," / "Brgds"), not "Best rates below"
SIGNOFF = re.compile(
    r"^[ \t]*(?:best regards|kind regards|warm regards|regards|rgds|brgds|b\.?\s?rgds|br|best|cheers|"
    r"thanks (?:and|&) regards|med vennlig hilsen|vennlig hilsen|mvh|hilsen)[ \t,.!/]*$",
    re.I | re.M)
DISCLAIMER = re.compile(
    r"^[ \t]*(?:this (?:e-?mail|message|communication)\b.{0,80}\b(?:confidential|intended)"
    r"|confidentiality notice|disclaimer\b|the information (?:contained )?in this"
    r"|please consider the environment|denne e-?posten?\b.{0,80}\bkonfidensiell)",
    re.I | re.M)
UNSUBSCRIBE = re.compile(r"^.*\b(?:unsubscribe|afmelden|avmeld|darse de baja|abmelden)\b.*$", re.I | re.M)
QUOTED_LINE = re.compile(r"^[ \t]*>.*\n?", re.M)
# header lines of a kept forward, and the separator lines above them
HEADER_LINE = re.compile(
    r"^[ \t>]*(?:(?:from|sent|to|cc|bcc|subject|date|fra|sendt|til|kopi|emne|dato|von|an|betreff|de|objet)"
    r"[ \t]*:.*|-{2,}.*(?:original message|opprinnelig melding|forwarded message|videresendt melding).*"
    r"|_{10,}[ \t]*|on .{5,120}\bwrote:[ \t]*|den .{5,120}\bskrev:[ \t]*)\n?",
    re.I | re.M)


def html_to_text(s):
    s = HTML_DROP.sub(" ", s)
    s = HTML_BREAK.sub("\n", s)
    s = HTML_CELL.sub("\t", s)
    s = HTML_TAG.sub("", s)
    return html.unescape(s)


def head_before(s, m, min_len):
    """s up to match m, or None if that would leave fewer than min_len characters."""
    head = s[:m.start()].rstrip()
    return head if len(head) >= min_len else None


def clean(s):
    if not s:
        return "", set()
    did = set()
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    if HTML_HINT.search(s):
        s = html_to_text(s)
        did.add("html")
    s = s.replace(" ", " ").replace("​", "").replace("﻿", "")

    m = REPLY.search(s)
    if m:
        head = head_before(s, m, REPLY_MIN_HEAD)
        if head is None:                         # the quoted part is the message
            s = s[:m.start()] + HEADER_LINE.sub("", s[m.start():])
            did.add("forward kept")
        else:
            s = QUOTED_LINE.sub("", head)
            did.add("reply cut")

    m = DISCLAIMER.search(s, len(s) // 3)        # only in the last two thirds
    if m and (head := head_before(s, m, TAIL_MIN_HEAD)) is not None:
        s = head
        did.add("disclaimer cut")
    ends = list(SIGNOFF.finditer(s))
    if ends and len(s) - ends[-1].start() <= SIGNATURE_MAX:
        if (head := head_before(s, ends[-1], TAIL_MIN_HEAD)) is not None:
            s = head
            did.add("signature cut")
    s, k = UNSUBSCRIBE.subn("", s)
    if k:
        did.add("unsubscribe line")

    for name, rx, token in (("email", EMAIL, "<email>"), ("url", URL, "<url>"), ("phone", PHONE, "<phone>")):
        s, k = rx.subn(token, s)
        if k:
            did.add(f"{name} masked")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" ?\n ?", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip(), did
