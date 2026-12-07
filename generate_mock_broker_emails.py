#!/usr/bin/env python3
"""
Mock shipbroker email generator
===============================

Generates synthetic, labelled shipbroking emails for practising LLM fine-tuning
(structured extraction) without touching real data. The labels use the same
schema as the real data, so one model, prompt and evaluator serve both:

  {"category": "CARGO" | "TONNAGE" | "TONNAGE_AND_CARGO",
   "items": [{"Size": ..., "LoadingArea": ..., "LoadingAreaClean": ..., ...}, ...]}

Raw fields (Size, Laycan, LoadingArea, OpenDate ...) are the text as written,
typos included; ...Clean fields and fields without a twin are normalised.
Only stated fields are present (Type and AddressCommission are always filled,
as in the real labels). Categories and the number of items per email follow
the real data, so some emails list several cargoes or vessels.

Stdlib only -- runs anywhere (laptop, IDUN login node) with Python 3.8+.

Boilerplate (--boilerplate realistic, the default)
--------------------------------------------------
Real broker emails are long mostly because of what surrounds the deal:
letterheads, tracking-image URLs, runs of blank lines, long signatures, legal
disclaimers, unsubscribe footers, forwarded and quoted threads, market
comments. Each email draws a target length from the real distribution and is
padded with these to reach it. Each broker house has a fixed profile
(letterhead, disclaimer, mailing-list footer), like real senders.
--boilerplate none gives short, clean emails.

Splits: extraction, not memorisation
------------------------------------
Names come from small lists, so with a random split every test charterer,
sender and vessel would also be in train, and a model could score well by
recalling names instead of reading them. Entities are therefore split into a
train pool and a held-out pool (stable, independent of --seed):

  train.jsonl      train pool
  val.jsonl        held-out pool  -> unseen senders, broker houses, charterers,
  test.jsonl       held-out pool     vessel names and some unseen ports
  test_iid.jsonl   train pool     -> same distribution as train

The gap between test_iid and test shows how much a model copies from the text
versus recalls from training.

Output (in --out dir, default data/mock)
----------------------------------------
  <split>.jsonl        {"id", "email", "labels", "meta"}
  <split>.chat.jsonl   {"id", "messages": [system, user, assistant(JSON labels)]}
  label_schema.json    categories, field lists, system prompt, held-out pools

meta (analysis only, not a label): pool, house, components (boilerplate added),
deal_span and item_spans ([start, end) offsets in the email), items (cargo type,
vessel type ... per item).

scripts/llm/build_mock_sft.py turns these files into the training pipeline's format.

Examples
--------
  python generate_mock_broker_emails.py --n 5000 --seed 42
  python generate_mock_broker_emails.py --n 5 --preview           # print a few
  python generate_mock_broker_emails.py --n 500 --boilerplate none --out data/mock_short
"""

from __future__ import annotations

import argparse
import json
import math
import random
import string
import zlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Domain tables
# ---------------------------------------------------------------------------

# Port pools by region. Real port names, generic usage.
PORTS = {
    "brazil": ["Tubarao", "Ponta da Madeira", "Itaguai", "Santos", "Paranagua", "Rio Grande"],
    "w_australia": ["Port Hedland", "Dampier", "Port Walcott"],
    "e_australia": ["Newcastle NSW", "Gladstone", "Hay Point", "Abbot Point"],
    "indonesia": ["Samarinda", "Taboneo", "Muara Pantai", "Adang Bay"],
    "china": ["Qingdao", "Rizhao", "Caofeidian", "Tianjin", "Ningbo", "Zhoushan", "Lanshan"],
    "japan_korea": ["Kashima", "Oita", "Pohang", "Gwangyang", "Mizushima"],
    "india": ["Paradip", "Visakhapatnam", "Krishnapatnam", "Mundra", "Kandla"],
    "us_gulf": ["Houston", "Corpus Christi", "New Orleans", "Mississippi River", "Beaumont"],
    "us_ec": ["Baltimore", "Hampton Roads"],
    "black_sea": ["Novorossiysk", "Constanta", "Odessa", "Chornomorsk"],
    "baltic": ["Primorsk", "Ust-Luga", "Gdansk", "Riga"],
    "nw_europe": ["Rotterdam", "Amsterdam", "Antwerp", "ARA", "Immingham", "Hamburg"],
    "med": ["Ceyhan", "Sidi Kerir", "Fos", "Lavera", "Trieste", "Algeciras"],
    "ag": ["Ras Tanura", "Fujairah", "Jebel Ali", "Basrah", "Mina al Ahmadi", "Ruwais"],
    "w_africa": ["Bonny", "Forcados", "Lome", "Lagos", "Kamsar"],
    "singapore": ["Singapore"],
    "s_america_wc": ["Callao", "Huasco", "Caldera"],
}

# Cargo taxonomy. Each entry: aliases used in text, vessel classes, qty range,
# unit, freight style, typical load/discharge regions.
CARGOES = {
    "iron_ore": dict(
        aliases=["iron ore", "iron ore fines", "IOF", "iron ore pellets", "ore", "pellets"],
        vessels=["Capesize", "Newcastlemax", "VLOC", "Kamsarmax"],
        qty=(70_000, 200_000), unit="mt", freight="pmt",
        load=["brazil", "w_australia", "s_america_wc", "w_africa"],
        disch=["china", "japan_korea", "nw_europe"]),
    "coal": dict(
        aliases=["coal", "steam coal", "thermal coal", "coking coal", "met coal", "PCI coal"],
        vessels=["Panamax", "Kamsarmax", "Supramax", "Capesize"],
        qty=(50_000, 160_000), unit="mt", freight="pmt",
        load=["indonesia", "e_australia", "us_ec", "baltic"],
        disch=["china", "india", "japan_korea", "nw_europe"]),
    "grain": dict(
        aliases=["grain", "HSS", "heavy grain soya sorghum", "wheat", "corn", "maize",
                 "soybeans", "soya beans", "barley"],
        vessels=["Panamax", "Kamsarmax", "Supramax", "Ultramax", "Handysize"],
        qty=(25_000, 75_000), unit="mt", freight="pmt",
        load=["brazil", "us_gulf", "black_sea", "baltic"],
        disch=["china", "med", "ag", "w_africa", "nw_europe"]),
    "fertilizer": dict(
        aliases=["urea", "bulk urea", "fertilizer", "ferts", "DAP", "potash", "MOP", "sulphur"],
        vessels=["Supramax", "Ultramax", "Handysize"],
        qty=(20_000, 60_000), unit="mt", freight="pmt",
        load=["ag", "baltic", "black_sea", "us_gulf"],
        disch=["india", "brazil", "us_gulf", "w_africa"]),
    "minerals": dict(
        aliases=["bauxite", "manganese ore", "nickel ore", "alumina", "chrome ore", "clinker"],
        vessels=["Supramax", "Ultramax", "Panamax", "Capesize"],
        qty=(30_000, 180_000), unit="mt", freight="pmt",
        load=["w_africa", "indonesia", "w_australia"],
        disch=["china", "india", "med"]),
    "steel": dict(
        aliases=["steel products", "steels", "HRC", "steel coils", "rebars", "wire rods", "steel billets"],
        vessels=["Supramax", "Handysize", "Ultramax"],
        qty=(10_000, 45_000), unit="mt", freight="pmt",
        load=["china", "japan_korea", "black_sea", "india"],
        disch=["us_gulf", "med", "ag", "nw_europe"]),
    "crude_oil": dict(
        aliases=["crude", "crude oil", "light crude", "CPC blend", "Urals", "WTI", "Arab Light"],
        vessels=["VLCC", "Suezmax", "Aframax"],
        qty=(80_000, 280_000), unit="mt", freight="ws",
        load=["ag", "w_africa", "us_gulf", "black_sea", "baltic", "med"],
        disch=["china", "india", "nw_europe", "med", "singapore"]),
    "cpp": dict(
        aliases=["CPP", "clean products", "ULSD", "gasoil", "naphtha", "jet", "jet/kero", "gasoline", "mogas"],
        vessels=["MR", "LR1", "LR2", "Handy tanker"],
        qty=(30_000, 90_000), unit="mt", freight="ws",
        load=["ag", "india", "us_gulf", "nw_europe", "singapore", "baltic"],
        disch=["nw_europe", "w_africa", "singapore", "us_ec", "med"]),
    "dpp": dict(
        aliases=["DPP", "dirty products", "fuel oil", "HSFO", "VLSFO", "VGO", "LSFO"],
        vessels=["Aframax", "Panamax tanker", "Suezmax"],
        qty=(55_000, 130_000), unit="mt", freight="ws",
        load=["baltic", "black_sea", "med", "us_gulf", "ag"],
        disch=["singapore", "nw_europe", "med", "us_gulf"]),
    "lpg": dict(
        aliases=["LPG", "propane", "butane", "propane/butane"],
        vessels=["VLGC", "MGC", "LGC"],
        qty=(20_000, 46_000), unit="mt", freight="lumpsum_or_pmt",
        load=["us_gulf", "ag"],
        disch=["china", "india", "japan_korea", "nw_europe"]),
    "lng": dict(
        aliases=["LNG", "lng cargo"],
        vessels=["LNG carrier", "Q-Flex", "174k cbm LNGC"],
        qty=(140_000, 174_000), unit="cbm", freight="day_rate",
        load=["us_gulf", "ag", "w_africa", "e_australia"],
        disch=["japan_korea", "china", "nw_europe", "india"]),
    "chemicals": dict(
        aliases=["chems", "easy chems", "methanol", "caustic soda", "MEG", "palm oil", "veg oil"],
        vessels=["Chemical tanker", "MR", "Stainless steel chemical tanker"],
        qty=(5_000, 40_000), unit="mt", freight="pmt",
        load=["us_gulf", "ag", "singapore", "nw_europe"],
        disch=["india", "china", "nw_europe", "med"]),
}

CARGO_TYPES = sorted(CARGOES)

DRY = {"iron_ore", "coal", "grain", "fertilizer", "minerals", "steel"}

# Fictional names only -- do NOT put real companies here.
# Broker houses must have distinct first words (it becomes the e-mail domain).
FIRST = ["Lars", "Ingrid", "Ola", "Kari", "Erik", "Silje", "Magnus", "Nora", "James", "Chen",
         "Priya", "Marco", "Anna", "Dimitris", "Yuki", "Sofia", "Henrik", "Maja", "Tore", "Hilde",
         "Bjorn", "Astrid", "Sven", "Liv", "Omar", "Fatima", "Ravi", "Aisha", "Kenji", "Mei",
         "Carlos", "Elena", "Nikos", "Ahmed", "Grace", "Tom"]
LAST = ["Hansen", "Berg", "Nilsen", "Larsen", "Smith", "Wang", "Patel", "Rossi", "Papadakis",
        "Tanaka", "Lund", "Dahl", "Moe", "Haugen", "Brown", "Kim", "Johansen", "Pedersen", "Olsen",
        "Jensen", "Singh", "Nakamura", "Lopez", "Garcia", "Ivanova", "Georgiou", "Lee", "Murphy",
        "Novak", "Strand", "Eriksen", "Bakke"]
BROKER_HOUSES = ["Northgate Shipbrokers", "Bluewater Chartering", "Fjordline Brokers AS",
                 "Polar Chartering", "Meridian Shipping Brokers", "Tidewater Brokers",
                 "Anchorpoint Chartering", "Skagerrak Shipbroking", "Stormkyst Shipbrokers",
                 "Kittiwake Chartering", "Halyard Shipbroking", "Saltmarsh Maritime",
                 "Granite Bay Brokers", "Westwind Chartering AS", "Brightwater Maritime",
                 "Ironbridge Chartering", "Coastline Shipbrokers Ltd", "Compass Rose Chartering",
                 "Ridgeway Shipbroking", "Lodestar Brokers", "Seaholm Chartering", "Vestkapp Shipbrokers AS",
                 "Quayside Maritime", "Bramble Chartering"]
CHARTERERS = ["Trafimex", "Glencorr", "Cargonia", "Ironvale", "Sunagri", "Nordic Grain Trading",
              "PetroVista", "Aurex Energy", "Kestrel Mining", "Meridian Steel", "GasNova",
              "Oceanic Agri", "Vale-Sur Minerals", "Baltic Fuels", "Corvane Trading", "Mistral Bulk",
              "Ardent Metals", "Solvika Chemicals", "Tessaro Energy", "Bramwell Grains",
              "Quillon Resources", "Fernhall Fertilisers", "Osprey Petroleum", "Karstad Minerals",
              "Lumen Gas", "Westmark Commodities", "Varanger Agri", "Halcyon Oil", "Dunmore Steel",
              "Pelican Bulk", "Zephyr Trading", "Orrin Chemicals"]
VESSEL_PREFIX = ["Nordic", "Ocean", "Star", "Golden", "Polar", "Pacific", "Atlantic", "Sea", "Silver",
                 "Bright", "Great", "Royal", "Eagle", "Coral", "Viking", "Arctic", "Island", "Blue",
                 "Crystal", "Emerald", "Northern", "Southern", "Aurora", "Storm", "Jade", "Ruby",
                 "Celtic", "Orient", "Iron", "Amber"]
VESSEL_SUFFIX = ["Falcon", "Spirit", "Dawn", "Pioneer", "Harmony", "Glory", "Venture", "Horizon",
                 "Trader", "Breeze", "Fortune", "Wave", "Phoenix", "Crown", "Explorer", "Merchant",
                 "Navigator", "Voyager", "Dream", "Legend", "Pride", "Princess", "Warrior", "Mariner",
                 "Champion", "Arrow", "Light", "Hope", "Tide", "Endeavour"]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]

# ---------------------------------------------------------------------------
# Entity pools (train vs held-out)
# ---------------------------------------------------------------------------

HELDOUT_FRAC = 0.3


def _heldout(xs: list[str], frac: float = HELDOUT_FRAC) -> set[str]:
    """Stable choice of ~frac of a list, independent of --seed and of list order."""
    k = max(1, round(frac * len(xs)))
    return set(sorted(xs, key=lambda x: zlib.crc32(x.encode()))[:k])


@dataclass
class Pool:
    name: str
    first: list
    last: list
    houses: list
    charterers: list
    v_prefix: list
    v_suffix: list
    ports: dict


def make_pools() -> dict[str, Pool]:
    lists = {"first": FIRST, "last": LAST, "houses": BROKER_HOUSES, "charterers": CHARTERERS,
             "v_prefix": VESSEL_PREFIX, "v_suffix": VESSEL_SUFFIX}
    held = {k: _heldout(v) for k, v in lists.items()}
    # Ports: hold out ~30% of each region with >= 3 ports; every region keeps train ports.
    held_ports = {r: _heldout(ps) if len(ps) >= 3 else set() for r, ps in PORTS.items()}
    train = Pool("train", ports={r: [p for p in ps if p not in held_ports[r]] for r, ps in PORTS.items()},
                 **{k: [x for x in v if x not in held[k]] for k, v in lists.items()})
    # Held-out ports where a region has them, otherwise the region's (seen) ports.
    heldout = Pool("heldout", ports={r: sorted(held_ports[r]) or list(ps) for r, ps in PORTS.items()},
                   **{k: [x for x in v if x in held[k]] for k, v in lists.items()})
    return {"train": train, "heldout": heldout}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def pick(rng: random.Random, xs):
    return rng.choice(xs)


def maybe(rng: random.Random, p: float) -> bool:
    return rng.random() < p


def person(rng, pool: Pool):
    return f"{pick(rng, pool.first)} {pick(rng, pool.last)}"


def vessel_name(rng, pool: Pool):
    name = f"{pick(rng, pool.v_prefix)} {pick(rng, pool.v_suffix)}"
    if maybe(rng, 0.1):
        name += pick(rng, [" II", " III", " I"])
    return name.upper() if maybe(rng, 0.6) else name


def ordinal(n: int) -> str:
    if 11 <= n % 100 <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def kfmt(n: int) -> str:
    """25000 -> '25k', 7500 -> '7.5k' (never rounds the value)."""
    return f"{n / 1000:g}k"


def fmt_laycan(rng, start: date, end: date) -> str:
    """Many real-world laycan spellings."""
    m1, m2 = MONTHS[start.month - 1], MONTHS[end.month - 1]
    same = start.month == end.month
    style = rng.randint(0, 6)
    if style == 0:
        return f"{start.day}-{end.day} {m1}" if same else f"{start.day} {m1}-{end.day} {m2}"
    if style == 1:
        return f"{start.day}/{end.day} {m1.lower()}" if same else f"{start.day} {m1.lower()}/{end.day} {m2.lower()}"
    if style == 2:
        return f"{ordinal(start.day)}-{ordinal(end.day)} {MONTHS_LONG[start.month-1]}" if same \
            else f"{ordinal(start.day)} {MONTHS_LONG[start.month-1]} - {ordinal(end.day)} {MONTHS_LONG[end.month-1]}"
    if style == 3:
        return f"{start:%d/%m}-{end:%d/%m}"
    if style == 4:
        return f"{start.day}-{end.day}{m1.upper()}" if same else f"{start.day}{m1.upper()}-{end.day}{m2.upper()}"
    if style == 5:
        return f"{start:%d.%m}-{end:%d.%m.%y}"
    return f"{m1} {start.day}-{end.day}" if same else f"{m1} {start.day}-{m2} {end.day}"


def fmt_qty(rng, qty: int, unit: str) -> tuple[str, int]:
    """Returns text + the tolerance in percent (0 if none). The text always states qty exactly."""
    if unit == "cbm":
        return f"{qty:,} cbm" if maybe(rng, 0.5) else f"{kfmt(qty)} cbm", 0
    tol = pick(rng, [5, 10, 10, 10, 0])
    forms = [f"{qty:,}", f"{qty}", kfmt(qty)]
    if qty % 1000 == 0:
        forms.append(f"{qty // 1000},000")
    base = pick(rng, forms)
    unit_txt = pick(rng, ["mt", "mts", "MT", "tons", "t"])
    if tol == 0:
        return f"{base} {unit_txt}", 0
    tag = pick(rng, ["mol", "moloo", "chopt", "more or less"])
    return f"{base} {unit_txt} {tol}{pick(rng, ['pct', '%', ' pct'])} {tag}", tol


def round_qty(q: int) -> int:
    return int(round(q / 5000.0) * 5000) if q > 20_000 else int(round(q / 500.0) * 500)


# ---------------------------------------------------------------------------
# Items in the real schema
# ---------------------------------------------------------------------------
#
# Labels follow the real data (data/example_data_llm.tsv, parsed_result):
#   {"category": CARGO | TONNAGE | TONNAGE_AND_CARGO, "items": [one object per cargo or ship]}
# A raw field (LoadingArea, Laycan, Size, OpenDate ...) holds the text as written, typos and case
# included; its ...Clean twin and the fields without a twin hold the normalised value. Only stated
# fields are present, except Type and AddressCommission, which the real labels always fill.

CARGO_FIELDS = ["Size", "Type", "Laycan", "Guidance", "Charterer", "Commodity", "SizeClean", "LoadingArea",
                "CargoComment", "LaycanEndDate", "VesselSegment", "DischargingArea", "LaycanStartDate",
                "BrokerCommission", "LoadingAreaClean", "AddressCommission", "LoadDischargeTerms",
                "DischargingAreaClean"]
TONNAGE_FIELDS = ["Type", "OpenDate", "OpenPort", "Commodity", "VesselDWT", "VesselName", "OpenEndDate",
                  "OpenLocation", "OpenPortClean", "OpenStartDate", "PositionComment", "VesselBuiltYear",
                  "OpenLocationClean"]
CATEGORIES = ["CARGO", "TONNAGE", "TONNAGE_AND_CARGO"]
CATEGORY_WEIGHTS = [0.505, 0.463, 0.032]            # measured on the real data
# Items per email by category (real data). A (lo, hi) bucket is drawn uniformly.
ITEM_COUNTS = {
    "CARGO": [(1, .85), (2, .094), (3, .024), (4, .009), (5, .007), ((6, 10), .015), ((11, 15), .002)],
    "TONNAGE": [(1, .70), (2, .081), (3, .055), (4, .074), (5, .019), ((6, 10), .033), ((11, 20), .036)],
    "TONNAGE_AND_CARGO": [(2, .5), (3, .05), (4, .3), (5, .05), ((6, 10), .07), ((11, 12), .03)],
}

VESSEL_DWT = {
    "Capesize": (170_000, 210_000), "Newcastlemax": (200_000, 210_000), "VLOC": (250_000, 400_000),
    "Kamsarmax": (80_000, 85_000), "Panamax": (74_000, 79_000), "Supramax": (52_000, 59_000),
    "Ultramax": (60_000, 66_000), "Handysize": (28_000, 39_000), "VLCC": (290_000, 320_000),
    "Suezmax": (150_000, 160_000), "Aframax": (100_000, 120_000), "Panamax tanker": (68_000, 76_000),
    "MR": (45_000, 52_000), "LR1": (70_000, 80_000), "LR2": (105_000, 115_000),
    "Handy tanker": (35_000, 40_000), "VLGC": (50_000, 60_000), "MGC": (30_000, 40_000),
    "LGC": (45_000, 50_000), "LNG carrier": (80_000, 95_000), "Q-Flex": (100_000, 110_000),
    "174k cbm LNGC": (85_000, 95_000), "Chemical tanker": (12_000, 25_000),
    "Stainless steel chemical tanker": (15_000, 25_000),
}


def make_freight(rng, cargo_type: str) -> str:
    style = CARGOES[cargo_type]["freight"]
    if style == "pmt":
        return f"USD {rng.uniform(6, 45):.2f} pmt"
    if style == "ws":
        return f"WS {rng.randint(45, 260)}"
    if style == "day_rate":
        return f"USD {rng.randint(25, 140) * 1000:,} pdpr"
    # lumpsum_or_pmt
    if maybe(rng, 0.5):
        return f"USD {rng.uniform(0.6, 3.2):.2f}m lumpsum"
    return f"USD {rng.randint(40, 180)} pmt"


def S(text, key=None):
    """A piece of a line; `key` names the label field the text states."""
    return (str(text), key)


def line(*parts):
    """A line made of plain strings and S(text, field) pieces."""
    return [p if isinstance(p, tuple) else (p, None) for p in parts]


@dataclass
class Item:
    kind: str                 # "cargo" | "tonnage"
    lines: list               # [[(text, field | None), ...], ...]
    fixed: dict               # label values that are not the text as written
    raw: dict                 # label field -> piece key whose (noised) text is the value
    subject: str
    info: dict                # for analysis only (cargo_type, vessel_type ...), not a label

    def labels(self, lines) -> dict:
        """The item's label dict, raw fields read back from the noised lines."""
        got = {}
        for ln in lines:
            for text, key in ln:
                if key:
                    got[key] = got.get(key, "") + text
        lab = dict(self.fixed)
        for name, key in self.raw.items():
            if key in got:
                lab[name] = " ".join(got[key].split())
        order = CARGO_FIELDS if self.kind == "cargo" else TONNAGE_FIELDS
        return {k: lab[k] for k in order if lab.get(k) is not None}


def noise_line(rng: random.Random, pieces: list, level: float) -> list:
    """Light realistic noise on one line: case changes, a dropped letter, a doubled space.

    Works piece by piece, so the raw label fields see exactly the noised text."""
    if level <= 0:
        return pieces
    text = "".join(t for t, _ in pieces)
    lower = maybe(rng, level * 0.3)
    upper = not lower and maybe(rng, level * 0.15)
    drop = -1
    if maybe(rng, level * 0.2) and len(text) > 10:
        i = rng.randrange(1, len(text) - 1)
        if text[i] in string.ascii_letters:
            drop = i                                     # typo: drop a letter
    space = text.find(" ") if maybe(rng, level * 0.2) else -1
    out, pos = [], 0
    for t, key in pieces:
        chars = []
        for j, ch in enumerate(t):
            if pos + j == drop:
                continue
            ch = ch.lower() if lower else ch.upper() if upper else ch
            chars.append(ch + " " if pos + j == space else ch)
        out.append(("".join(chars), key))
        pos += len(t)
    return out


def laycan_text(rng, start: date, end: date):
    """(text, end or None); about a third of laycans give only a start date (as in the real labels)."""
    if maybe(rng, 0.3):
        m = MONTHS[start.month - 1]
        return pick(rng, [f"{start.day} {m} onwards", f"fm {start.day} {m}", f"{start.day} {m.upper()} onwds"]), None
    return fmt_laycan(rng, start, end), end


def terms_lines(rng, dry: bool) -> list:
    """Load/discharge terms; a rates line (~60%, as in the real labels) is labelled LoadDischargeTerms."""
    rates = maybe(rng, 0.62)
    if dry:
        rate = S(pick(rng, [f"{rng.randint(5, 40)},000 mt shinc / {rng.randint(5, 40)},000 mt shinc",
                            f"ldg {rng.randint(10, 60)}k shinc / dischg {rng.randint(5, 30)}k shex",
                            "load 25k shinc / disch cqd",
                            f"{rng.randint(8, 30)}k sshinc / {rng.randint(8, 30)}k sshex eiu"]),
                 "LoadDischargeTerms") if rates else pick(rng, ["cqd both ends", "terms as per cp"])
        lines = [line(pick(rng, ["1 sb 1 sp each end aaaa", "1SB1SP bends", "1/1 sb sp aa",
                                 "1 sb 1 sp both ends always afloat"])),
                 line(rate),
                 line(pick(rng, ["fio s/t", "fiost bss 1/1", "fio basis", "fios trimmed",
                                 "free in/out stowed trimmed"]))]
    else:
        rate = S(pick(rng, [f"{rng.randint(72, 96)} hrs ttl laytime shinc", "laytime 72 hrs + 6 hrs nor"]),
                 "LoadDischargeTerms") if rates else pick(rng, ["worldscale terms", "otherwise as per cp"])
        lines = [line(pick(rng, ["1/1 bss", "1-2 sp ags", "1sb1sp", "1-2 sb/sp each end"])), line(rate)]
    if maybe(rng, 0.4):
        lines.append(line(pick(rng, [f"dem usd {rng.randint(8, 40)},000 pdpr / hd", "dem/des as per cp", "no des"])))
    return lines


CARGO_COMMENTS = ["no Iranian/Syrian/Cuban flags", "max 20 yrs old", "vsl to be ISM/ISPS compliant", "gless ok",
                  "geared pref", "subj stem", "sanctions clause as per bimco", "max 25 yrs", "no 2nd hand vsls",
                  "tct abt 30-35 days", "cgo can be split", "1 voyage only"]
POSITION_COMMENTS = ["gless", "4 x 30t cranes", "co2 fitted", "scrubber fitted", "IMO 2/3", "coated",
                     "epoxy coated tks", "grabs fitted", "eco design", "logs fitted", "box shaped holds"]


def iso(d):
    return d.isoformat() if d else None


def cargo_item(rng, pool: Pool, sent: date) -> Item:
    ct = pick(rng, CARGO_TYPES)
    spec = CARGOES[ct]
    vtype = pick(rng, spec["vessels"])
    dwt = round(rng.randint(*VESSEL_DWT[vtype]), -2)
    qty = round_qty(rng.randint(*spec["qty"]))
    if spec["unit"] == "mt":
        qty = min(qty, int(dwt * 0.95) // 1000 * 1000) or qty
    start = sent + timedelta(days=rng.randint(3, 50))
    end = start + timedelta(days=rng.randint(2, 15))
    load = pick(rng, pool.ports[pick(rng, spec["load"])])
    disch = pick(rng, pool.ports[pick(rng, spec["disch"])])
    alias = pick(rng, spec["aliases"])
    charterer = pick(rng, pool.charterers)
    comm = pick(rng, [1.25, 2.5, 3.75, 3.75, 5.0])
    qty_txt, tol = fmt_qty(rng, qty, spec["unit"])
    lc, end = laycan_text(rng, start, end)

    size_clean = {"Amount": qty, "PlusPercentage": tol or None, "MinusPercentage": tol or None}
    fixed = {"Type": "spot", "Commodity": alias, "AddressCommission": 0,
             "SizeClean": {k: v for k, v in size_clean.items() if v is not None},
             "LoadingAreaClean": load, "DischargingAreaClean": disch,
             "LaycanStartDate": iso(start), "LaycanEndDate": iso(end)}
    raw = {k: k for k in ["Size", "Laycan", "LoadingArea", "DischargingArea", "LoadDischargeTerms"]}
    lines = []
    if maybe(rng, 0.45):
        fixed["Charterer"] = charterer
        lines.append(pick(rng, [line("a/c ", S(charterer, "Charterer")), line("acct ", S(charterer, "Charterer")),
                                line("chrtrs: ", S(charterer, "Charterer")), line("for ", S(charterer, "Charterer")),
                                line(S(charterer, "Charterer"), " cargo")]))
    lines.append(line(S(qty_txt, "Size"), " ", S(alias, "Commodity")))
    lines.append(line(S(load, "LoadingArea"), " / ", S(disch, "DischargingArea")) if maybe(rng, 0.5)
                 else line("ldg ", S(load, "LoadingArea"), " - dischg ", S(disch, "DischargingArea")))
    lines.append(line(pick(rng, ["laycan ", "l/c ", "lay/can "]), S(lc, "Laycan")))
    if maybe(rng, 0.1):
        fixed["VesselSegment"] = vtype
        lines.append(line(S(vtype, "VesselSegment"), " pref") if maybe(rng, 0.6)
                     else line("ideally ", S(vtype, "VesselSegment"), " size"))
    lines += terms_lines(rng, ct in DRY)
    if maybe(rng, 0.08):
        raw["Guidance"] = "Guidance"
        lines.append(line(pick(rng, ["chrtrs idea ", "frt idea abt ", "last done abt "]),
                          S(make_freight(rng, ct), "Guidance")))
    if maybe(rng, 0.6):
        if maybe(rng, 0.4):
            fixed["AddressCommission"] = comm
            lines.append(line(S(comm, "AddressCommission"), "% adcom"))
        else:
            fixed["BrokerCommission"] = comm
            lines.append(pick(rng, [line(S(comm, "BrokerCommission"), " pct ttl comm"),
                                    line("ttl ", S(comm, "BrokerCommission"), " pct incl this end"),
                                    line("comm ", S(comm, "BrokerCommission"), "% ttl")]))
    if maybe(rng, 0.7):
        raw["CargoComment"] = "CargoComment"
        lines.append(line(S(pick(rng, CARGO_COMMENTS), "CargoComment")))
    if maybe(rng, 0.2):
        rng.shuffle(lines)
    subject = pick(rng, [f"{alias.upper()} {load}/{disch} {lc}", f"FIRM ORDER - {kfmt(qty)} {alias} {lc}",
                         f"Cargo: {alias} ex {load}", f"ORDER // {alias} ex {load}"]
                        + ([f"{vtype} req'd {lc} {load}"] if "VesselSegment" in fixed else [])
                        + ([f"ORDER // {charterer} // {alias}"] if "Charterer" in fixed else []))
    return Item("cargo", lines, fixed, raw, subject,
                {"kind": "cargo", "cargo_type": ct, "vessel_type": vtype, "unit": spec["unit"],
                 "charterer": charterer, "load": load, "disch": disch})


def tonnage_item(rng, pool: Pool, sent: date, compact: bool = False) -> Item:
    pref = pick(rng, CARGO_TYPES)
    vtype = pick(rng, CARGOES[pref]["vessels"])
    dwt = round(rng.randint(*VESSEL_DWT[vtype]), -2)
    name = vessel_name(rng, pool)
    port = pick(rng, pool.ports[pick(rng, list(pool.ports))])
    year = rng.randint(2006, 2024)
    style = rng.randint(0, 3)
    start = sent + timedelta(days=rng.randint(0, 30))
    end = start
    if style == 0:
        date_txt = f"{start.day} {MONTHS[start.month - 1]}"
    elif style == 1:
        start = end = sent                               # "prompt" = open now
        date_txt = pick(rng, ["ppt", "prompt", "spot"])
    elif style == 2:
        date_txt = f"{start:%d/%m}"
    else:
        end = start + timedelta(days=rng.randint(2, 5))
        date_txt = fmt_laycan(rng, start, end)
    if compact or maybe(rng, 0.4):
        dwt = round(dwt / 1000) * 1000                  # the label is what the text states
        dwt_txt = f"{kfmt(dwt)} dwt {vtype}"
    else:
        dwt_txt = f"{vtype} {dwt:,} dwt"

    fixed = {"Type": "spot", "VesselName": name, "VesselDWT": dwt, "OpenPortClean": port,
             "OpenLocationClean": port, "OpenStartDate": iso(start), "OpenEndDate": iso(end)}
    raw = {"OpenDate": "OpenDate", "OpenPort": "OpenPort", "OpenLocation": "OpenPort"}
    show_year = maybe(rng, 0.65)
    if show_year:
        fixed["VesselBuiltYear"] = year
    if compact:
        parts = [S(name, "VesselName"), " - ", dwt_txt]
        if show_year:
            parts += [" - blt ", S(year, "VesselBuiltYear")]
        parts += [" - open ", S(port, "OpenPort"), " ", S(date_txt, "OpenDate")]
        lines = [line(*parts)]
    else:
        open_line = {0: line("opn ", S(port, "OpenPort"), " ", S(date_txt, "OpenDate")),
                     1: line("open ", S(port, "OpenPort"), " ", S(date_txt, "OpenDate")),
                     2: line("Open ", S(port, "OpenPort"), " ", S(date_txt, "OpenDate")),
                     3: line("dop ", S(port, "OpenPort"), " ", S(date_txt, "OpenDate"))}[style]
        lines = [line("MV ", S(name, "VesselName")) if maybe(rng, 0.7) else line(S(name, "VesselName")),
                 line(dwt_txt)]
        if show_year:
            lines.append(line("blt ", S(year, "VesselBuiltYear"), pick(rng, [" jpn", " chn", " kor", ""])))
        lines.append(open_line)
        if maybe(rng, 0.35):
            alias = pick(rng, CARGOES[pref]["aliases"])
            fixed["Commodity"] = alias
            lines.append(line("owners pref ", S(alias, "Commodity"), " or similar"))
        if maybe(rng, 0.55):
            raw["PositionComment"] = "PositionComment"
            lines.append(line(S(pick(rng, POSITION_COMMENTS), "PositionComment")))
        if maybe(rng, 0.3):
            lines.append(line(pick(rng, ["all details abt", "full description on request"])))
    subject = pick(rng, [f"{name} open {port}", f"Tonnage: {vtype} {port}", f"POSITION // {name}",
                         f"{vtype} available {port}"])
    return Item("tonnage", lines, fixed, raw, subject,
                {"kind": "tonnage", "pref_cargo": pref, "vessel_type": vtype, "vessel_name": name, "open": port})


def draw_count(rng, category: str) -> int:
    buckets = ITEM_COUNTS[category]
    b = rng.choices([b for b, _ in buckets], [w for _, w in buckets])[0]
    return rng.randint(*b) if isinstance(b, tuple) else b


def sample_items(rng, pool: Pool, sent: date, max_items: int = 20) -> tuple[str, list]:
    category = rng.choices(CATEGORIES, CATEGORY_WEIGHTS)[0]
    n = min(draw_count(rng, category), max_items)
    if category == "CARGO":
        n_cargo = n
    elif category == "TONNAGE":
        n_cargo = 0
    else:
        n_cargo = rng.randint(1, n - 1)
    n_ton = n - n_cargo
    compact = n_ton >= 3 and maybe(rng, 0.7) or n_ton == 2 and maybe(rng, 0.4)
    items = [cargo_item(rng, pool, sent) for _ in range(n_cargo)]
    names = set()
    for _ in range(n_ton):
        for _try in range(20):                    # no vessel twice in one list
            it = tonnage_item(rng, pool, sent, compact)
            if it.fixed["VesselName"].upper() not in names:
                break
        names.add(it.fixed["VesselName"].upper())
        items.append(it)
    return category, items


CARGO_HEADS = ["Pls offer suitable tonnage for below:", "Firm requirement, pls propose:",
               "Looking for tonnage as follows:", "Pls propose suitable vessels for:",
               "We are in the market for:", "Fresh enquiry, pls work:"]
CARGO_LIST_HEADS = ["Pls offer suitable tonnage for below cargoes:", "Fresh enquiries, pls work:",
                    "We are in the market for the following:", "Cargo list:", "Pls propose for below orders:"]
TONNAGE_HEADS = ["Pls propose cargoes for:", "Owners looking for employment for:",
                 "Pls work suitable business for:", "Free vessel:"]
TONNAGE_LIST_HEADS = ["Pls find our open positions:", "Open tonnage list:", "Owners' open vessels as follows:",
                      "Pls propose cargoes for below vessels:", "Our positions:"]


def render_body(rng, items: list, noise: float):
    """Body text, the items' label dicts, item spans [start, end) in the body, and a subject."""
    rows = []                                   # (pieces, item index | None); [] = blank line
    cargo = [i for i, it in enumerate(items) if it.kind == "cargo"]
    ton = [i for i, it in enumerate(items) if it.kind == "tonnage"]
    if cargo:
        rows.append((line(pick(rng, CARGO_LIST_HEADS if len(cargo) > 1 else CARGO_HEADS)), None))
        for k, i in enumerate(cargo):
            if len(cargo) > 1:
                rows += [([], None), (line(pick(rng, [f"{k + 1})", f"{k + 1}.", f"Cargo {k + 1}:"])), None)]
            rows += [(ln, i) for ln in items[i].lines]
    if ton:
        if cargo:
            rows.append(([], None))
        head = TONNAGE_LIST_HEADS if len(ton) > 1 else TONNAGE_HEADS
        rows.append((line(pick(rng, ["Also open:", "Owners also have:"] if cargo else head)), None))
        for i in ton:
            if len(items[i].lines) > 1 and len(items) > 1:   # list blocks get a blank line; one-liners stack
                rows.append(([], None))
            rows += [(ln, i) for ln in items[i].lines]

    noised = [(noise_line(rng, ln, noise), i) for ln, i in rows]
    texts, spans, pos = [], {}, 0
    for ln, i in noised:
        t = "".join(p for p, _ in ln)
        if i is not None:
            s, e = spans.get(i, (pos, pos))
            spans[i] = (s, pos + len(t))
        texts.append(t)
        pos += len(t) + 1
    body = "\n".join(texts)
    labels = [items[i].labels([ln for ln, j in noised if j == i]) for i in range(len(items))]

    if len(items) == 1:
        subject = items[0].subject
    elif not ton:
        subject = pick(rng, ["Cargo list", f"{len(items)} fresh cargoes", "Fresh orders", "ORDERS // pls work"])
    elif not cargo:
        subject = pick(rng, ["Open positions", "Tonnage list", f"{len(items)} vessels open", "OPEN TONNAGE"])
    else:
        subject = pick(rng, ["Cargoes + tonnage", "Market circular", "Orders and positions"])
    return body, labels, [list(spans[i]) for i in range(len(items))], subject


# ---------------------------------------------------------------------------
# Boilerplate around the deal
# ---------------------------------------------------------------------------

GREETINGS = ["Hi all,", "Good morning,", "Dear Sirs,", "Hello,", "Gm all,", "Morning team,",
             "Dear colleagues,", "Hi,", "", "Pls note:"]
SIGNOFFS = ["Brgds", "Best regards", "Rgds", "BR", "Kind regards", "Thx & rgds", "Cheers", "B.rgds"]

CITIES = [("Oslo", "+47"), ("Bergen", "+47"), ("London", "+44"), ("Singapore", "+65"), ("Athens", "+30"),
          ("Piraeus", "+30"), ("Hamburg", "+49"), ("Geneva", "+41"), ("Dubai", "+971"),
          ("Copenhagen", "+45"), ("Stamford", "+1"), ("Mumbai", "+91"), ("Shanghai", "+86")]
STREETS = ["Harbour Street", "Strandgaten", "Quay Road", "Akersgata", "Marina Boulevard", "Dock Lane",
           "Kai Strasse", "Akti Miaouli", "Bryggen", "Wharf Road"]
TITLES = ["Shipbroker", "Senior Broker", "Chartering Manager", "Dry Cargo Broker", "Tanker Broker",
          "Head of Chartering", "Junior Broker", "Gas Desk", "Projects & Chartering"]

DISCLAIMERS = [
    "CONFIDENTIALITY NOTICE: This e-mail message and any attachments are confidential and may be legally "
    "privileged. They are intended solely for the use of the addressee(s). If you are not the intended "
    "recipient, please notify the sender immediately by return e-mail and delete this message from your "
    "system. Any unauthorised use, disclosure, copying or distribution of this message or its contents is "
    "strictly prohibited.",
    "All negotiations are subject to final terms, details and contract. Information about vessels and "
    "cargoes is given in good faith but without guarantee, and {house} accepts no responsibility for any "
    "errors or omissions. We act as brokers only.",
    "E-mail transmissions cannot be guaranteed to be secure or error-free, as information could be "
    "intercepted, corrupted, lost, destroyed, arrive late or incomplete, or contain viruses. The sender "
    "therefore does not accept liability for any errors or omissions in the contents of this message "
    "which arise as a result of e-mail transmission.",
    "SANCTIONS: {house} complies with all applicable sanctions regulations. We will not engage in any "
    "business involving sanctioned persons, entities, vessels or jurisdictions, and all business is "
    "subject to satisfactory sanctions screening of all parties involved.",
    "PRIVACY: We process personal data in accordance with applicable data protection law. For "
    "information on how we collect and use your personal data, please see our privacy notice at "
    "https://www.{domain}/privacy. You may at any time ask us to stop sending you market information.",
    "This message has been scanned for viruses and dangerous content and is believed to be clean. "
    "Please consider the environment before printing this e-mail.",
]

CHASERS = ["Hi, any interest on below?", "Pls revert on below, chrtrs pushing.", "Still firm - pls offer.",
           "Any feedback on this one?", "Gentle reminder below.", "Pls see below, still looking.",
           "Any update pls?", "Following up on the below."]
FORWARD_NOTES = ["FYI", "Pls see below", "FYI - pls advise if of interest", "For your consideration",
                 "Fwd for info", ""]
ATTN = ["ATTN CHARTERING DESK", "ATTN: DRY CARGO DEPT", "ATTN TANKER DESK", "TO: ALL OWNERS/OPERATORS",
        "ATTN PROJECT DESK", "ATTN: OPERATIONS / CHARTERING"]


@dataclass
class House:
    name: str
    domain: str
    city: str
    phone_cc: str
    street: str
    disclaimer: str           # may be empty
    mass_mail: bool           # sends via a mailing list (tracking images + unsubscribe footer)
    letterhead: bool          # puts a letterhead block on top


def house_profile(name: str) -> House:
    """Fixed per house (like real senders, whose disclaimers/footers repeat)."""
    r = random.Random(f"house-{name}")
    domain = f"{name.split()[0].lower()}.example"
    city, cc = pick(r, CITIES)
    n_disc = r.choices([0, 1, 2, 3, 4], [0.6, 0.15, 0.12, 0.08, 0.05])[0]
    disc = "\n\n".join(t.format(house=name, domain=domain) for t in r.sample(DISCLAIMERS, n_disc))
    return House(name, domain, city, cc, f"{r.randint(1, 120)} {pick(r, STREETS)}", disc,
                 mass_mail=maybe(r, 0.2), letterhead=maybe(r, 0.3))


def _token(rng, n=24):
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(n))


def phone(rng, cc):
    return f"{cc} {rng.randint(20, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)}"


def letterhead(rng, h: House) -> str:
    sep = pick(rng, ["=" * 53, "-" * 60, "_" * 48, "*" * 40])
    return "\n".join([h.name.upper(), f"{h.street}, {h.city}",
                      f"TEL: {phone(rng, h.phone_cc)} / FAX: {phone(rng, h.phone_cc)}",
                      f"E-MAIL: chartering@{h.domain}; ops@{h.domain}", sep])


def tracking_lines(rng, h: House) -> str:
    n = rng.randint(1, 3)
    return "\n".join(pick(rng, [f"[https://mx{rng.randint(1, 9)}.mailtrack.example:8080/image/{_token(rng)}=={_token(rng, 8)}]",
                                f"[cid:image00{rng.randint(1, 9)}.png@01DA{_token(rng, 4).upper()}.{_token(rng, 8).upper()}]",
                                f"[https://www.{h.domain}/img/banner_{rng.randint(1, 20)}.png]"]) for _ in range(n))


def signature(rng, sender: str, h: House, long: bool) -> str:
    me = random.Random(f"sig-{sender}-{h.name}")  # a person's title and numbers stay the same
    title, direct, mobile = pick(me, TITLES), phone(me, h.phone_cc), phone(me, h.phone_cc)
    lines = [pick(rng, SIGNOFFS), sender, h.name]
    if long:
        lines.insert(2, title)
        lines += [f"{h.street}, {h.city}",
                  f"Direct: {direct}",
                  f"Mobile: {mobile}",
                  f"E-mail: {sender.split()[0].lower()}@{h.domain} | chartering@{h.domain}",
                  f"Web: https://www.{h.domain}"]
        if maybe(rng, 0.5):
            lines.append(f"LinkedIn: https://www.linkedin.example/company/{h.domain.split('.')[0]}")
        if maybe(rng, 0.3):
            lines.append(f"Skype: {sender.split()[0].lower()}.{h.domain.split('.')[0]}")
    elif maybe(rng, 0.5):
        lines.append(f"Mob: {mobile}")
    return "\n".join(lines)


def unsubscribe(rng, h: House) -> str:
    return "\n".join([
        "-" * 40,
        f"You are receiving this e-mail because you are on the {h.name} market distribution list.",
        f"To unsubscribe click here: https://lists.{h.domain}/unsubscribe?u={_token(rng)}&id={_token(rng, 10)}",
        f"Update your preferences: https://lists.{h.domain}/profile?u={_token(rng)}",
        f"{h.name}, {h.street}, {h.city}",
        f"[https://lists.{h.domain}/open/{_token(rng, 32)}.gif]"])


MKT_SUBJ = ["Capesize", "Panamax", "Supramax", "Handysize", "VLCC", "Suezmax", "Aframax", "MR", "LR2", "VLGC",
            "LNG spot", "the period market", "the FFA curve", "bunker prices"]
MKT_VERB = ["firmed", "softened", "held steady", "came under pressure", "rebounded", "drifted lower",
            "traded sideways", "found support"]
MKT_WHERE = ["in the Atlantic", "in the Pacific", "ex AG", "ex Brazil", "in the Med", "in the North Sea",
             "out of the US Gulf", "in the Far East", "on the transpacific round", "ex West Africa"]
MKT_TAIL = ["as tonnage lists tightened", "on the back of fresh enquiry", "with owners resisting lower levels",
            "amid a lack of fresh cargoes", "as charterers held back", "with holiday-thinned activity",
            "while period interest remained limited", "as port congestion eased"]


def market_paragraph(rng, n_sent: int) -> str:
    sents = []
    for _ in range(n_sent):
        subj = pick(rng, MKT_SUBJ)
        sents.append(f"{subj[0].upper() + subj[1:]} {pick(rng, MKT_VERB)} {pick(rng, MKT_WHERE)} {pick(rng, MKT_TAIL)}.")
    return " ".join(sents)


def market_report(rng, chars: int) -> str:
    """Weekly-report block of about `chars` characters (the long tail of the length distribution)."""
    rows = ["Index / route            This wk    Last wk    Chg"]
    for seg in rng.sample(list(VESSEL_DWT), rng.randint(6, 14)):
        a, b = rng.randint(5_000, 60_000), rng.randint(5_000, 60_000)
        rows.append(f"{seg + ' avg t/c':<24} {a:>8,} {b:>9,} {a - b:>+7,}")
    parts = [pick(rng, ["WEEKLY MARKET REPORT", "Market comments", "WEEK IN BRIEF", "Market overview"]), "", *rows, ""]
    size = sum(len(p) + 1 for p in parts)
    while size < chars:
        sec = [f"{pick(rng, MKT_SUBJ).upper()}:", market_paragraph(rng, rng.randint(2, 7)), ""]
        parts += sec
        size += sum(len(p) + 1 for p in sec)
    return "\n".join(parts)


# Email length in Qwen2.5 tokens at these percentiles of the real data (data/example_data_llm.tsv,
# duplicates dropped). Only these aggregate numbers are used, no real text.
REAL_TOKEN_PERCENTILES = [(0, 2), (2.5, 66), (5, 125), (10, 208), (20, 331), (30, 474), (40, 611), (50, 759),
                          (60, 992), (70, 1234), (80, 1634), (90, 2007), (95, 2297), (97.5, 3644),
                          (99, 6326), (99.5, 9033)]
CHARS_PER_TOKEN = 3.4         # measured on the mock emails
PROSE_CHARS_PER_TOKEN = 3.9   # plain English (market report) packs more characters per token


def sample_length_chars(rng) -> int:
    """Target email length, drawn from the real distribution (log-linear between percentiles)."""
    u = rng.uniform(0, 99.5)
    for (p0, t0), (p1, t1) in zip(REAL_TOKEN_PERCENTILES, REAL_TOKEN_PERCENTILES[1:]):
        if u <= p1:
            f = (u - p0) / (p1 - p0)
            return int(math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0))) * CHARS_PER_TOKEN)
    return int(REAL_TOKEN_PERCENTILES[-1][1] * CHARS_PER_TOKEN)


def blank_run(rng) -> str:
    return "\n" * rng.randint(3, 40)


@dataclass
class Rendered:
    email: str
    components: list
    deal_span: tuple
    house: str          # broker house that sent the deal (not the forwarder)


def compose(blocks: list[tuple[str, str]]) -> tuple[str, tuple]:
    """Join (kind, text) blocks with blank lines; return text + span of the 'deal' block."""
    out, pos, span = [], 0, None
    for kind, text in blocks:
        if out:
            out.append("\n\n")
            pos += 2
        if kind == "deal":
            span = (pos, pos + len(text))
        out.append(text)
        pos += len(text)
    return "".join(out), span


def header(sender, house, sent, subj, to=None, full=False, clock="09:00"):
    email = f"{sender.split()[0].lower()}@{house.domain}"
    if full:  # quoted / forwarded header style
        return "\n".join([f"From: {sender} <{email}>", f"Sent: {sent:%A, %d %B %Y} {clock}",
                          f"To: {to or 'chartering list'}", f"Subject: {subj}"])
    return f"From: {sender} <{email}>\nDate: {sent:%d %b %Y}\nSubject: {subj}"


def render(rng: random.Random, subj: str, body: str, sent: date, pool: Pool, boilerplate: bool) -> Rendered:
    """Wrap the deal body in header, greeting, signature and (optionally) boilerplate."""
    sender = person(rng, pool)
    house = house_profile(pick(rng, pool.houses))
    greet = pick(rng, GREETINGS)
    comps = []

    if not boilerplate:
        blocks = [("header", header(sender, house, sent, subj))]
        if maybe(rng, 0.1):
            blocks.append(("fwd", "-----Forwarded message-----"))
        if greet:
            blocks.append(("greet", greet))
        blocks += [("deal", body), ("sig", signature(rng, sender, house, long=False))]
        text, span = compose(blocks)
        return Rendered(text, comps, span, house.name)

    # --- the original message (the one that carries the deal) ---
    # Fixed by the house profile: tracking images, letterhead, disclaimer, mailing-list footer.
    pre = []
    if house.mass_mail and maybe(rng, 0.8):
        pre.append(("tracking", tracking_lines(rng, house)))
    if house.letterhead:
        pre.append(("letterhead", letterhead(rng, house)))
    if maybe(rng, 0.15):
        pre.append(("attn", pick(rng, ATTN)))
    if greet:
        pre.append(("greet", greet))
    sigs = {False: signature(rng, sender, house, long=False), True: signature(rng, sender, house, long=True)}
    disclaimer = house.disclaimer if house.disclaimer and maybe(rng, 0.9) else ""
    footer = unsubscribe(rng, house) if house.mass_mail else ""

    # Optional parts, added below until the email reaches a length drawn from the real distribution.
    me = person(rng, pool)
    my_house = house if maybe(rng, 0.4) else house_profile(pick(rng, pool.houses))
    orig_sent = sent - timedelta(days=rng.randint(0, 2))
    deal_clock = f"{rng.randint(7, 9):02d}:{rng.randint(0, 59):02d}"
    opt = {"long_signature": False, "blank_lines": "", "market_comment": [], "market_report": "",
           "wrap": None, "levels": []}

    def wrapper(kind):
        if kind == "forward":
            note = pick(rng, FORWARD_NOTES) or "-"
            sep = pick(rng, ["-----Forwarded message-----", "---------- Forwarded message ---------",
                             "Begin forwarded message:"])
            top_subj = f"{pick(rng, ['FW', 'Fwd', 'FWD'])}: {subj}"
        else:
            note = pick(rng, CHASERS)
            sep = pick(rng, ["-----Original Message-----", "________________________________"])
            top_subj = f"{pick(rng, ['RE', 'Re', 'SV'])}: {subj}"
        top = [("header", header(me, my_house, sent, top_subj)), ("note", note),
               ("sig", signature(rng, me, my_house, long=maybe(rng, 0.5)))]
        if my_house.disclaimer and maybe(rng, 0.5):
            top.append(("disclaimer", my_house.disclaimer))
        return {"kind": kind, "top": top, "sep": sep}

    def thread_level(i):
        """An intermediate reply between the chaser on top and the deal at the bottom."""
        who, h = (sender, house) if i % 2 == 0 else (me, my_house)
        clock = f"{17 - 2 * i:02d}:{rng.randint(0, 59):02d}"  # i = 0 is the newest quoted reply
        hdr = header(who, h, sent, "RE: " + subj, to="chartering list", full=True, clock=clock)
        lvl = [("sep", f"{opt['wrap']['sep']}\n{hdr}"),
               ("note", pick(rng, ["Noted with thanks, will revert.", "Pls advise any interest.", "Thanks, checking.",
                                   "Owners asking for more details on below.", "Any news? Chrtrs keen.",
                                   "Pls keep us posted.", "Still working, will revert asap."])),
               ("sig", signature(rng, who, h, long=maybe(rng, 0.5)))]
        if h.disclaimer and maybe(rng, 0.5):
            lvl.append(("disclaimer", h.disclaimer))
        return lvl

    def assemble():
        inner = pre + [("deal", body)]
        inner += [("market", p) for p in opt["market_comment"]]
        if opt["blank_lines"]:
            inner.append(("blank", opt["blank_lines"]))
        inner.append(("sig", sigs[opt["long_signature"]]))
        if opt["market_report"]:
            inner.append(("report", opt["market_report"]))
        if disclaimer:
            inner.append(("disclaimer", disclaimer))
        if footer:
            inner.append(("unsubscribe", footer))
        w = opt["wrap"]
        if w is None:
            return [("header", header(sender, house, sent, subj))] + inner
        quoted = header(sender, house, orig_sent, subj, to=f"chartering@{my_house.domain}", full=True,
                        clock=deal_clock)
        return w["top"] + [b for lvl in opt["levels"] for b in lvl] + [("sep", f"{w['sep']}\n{quoted}")] + inner

    target = sample_length_chars(rng)
    while True:
        budget = target - len(compose(assemble())[0])
        if budget < 120:
            break
        cands = []
        if not opt["long_signature"]:
            cands.append(("long_signature", 3))
        if not opt["blank_lines"]:
            cands.append(("blank_lines", 1))
        if len(opt["market_comment"]) < 2:
            cands.append(("market_comment", 2))
        if opt["wrap"] is None:
            cands += [("forward", 1), ("thread", 1)]
        elif opt["wrap"]["kind"] == "thread" and len(opt["levels"]) < 3:
            cands.append(("thread_level", 2))
        if not opt["market_report"] and budget > 1500:
            cands.append(("market_report", 4 if budget > 6000 else 1 if budget > 2500 else 0.3))
        if not cands:
            break
        choice = rng.choices([c for c, _ in cands], [w for _, w in cands])[0]
        if choice == "long_signature":
            opt["long_signature"] = True
        elif choice == "blank_lines":
            opt["blank_lines"] = blank_run(rng)
        elif choice == "market_comment":
            opt["market_comment"].append(market_paragraph(rng, max(1, min(8, budget // 110))))
        elif choice in ("forward", "thread"):
            opt["wrap"] = wrapper(choice)
        elif choice == "thread_level":
            opt["levels"].append(thread_level(len(opt["levels"])))
        else:
            opt["market_report"] = market_report(rng, int(budget * PROSE_CHARS_PER_TOKEN / CHARS_PER_TOKEN))

    comps = [k for k, _ in pre if k in ("tracking", "letterhead")]
    comps += [k for k in ("long_signature", "blank_lines", "market_comment", "market_report") if opt[k]]
    comps += ["disclaimer"] * bool(disclaimer) + ["unsubscribe"] * bool(footer)
    if opt["wrap"]:
        comps.append(opt["wrap"]["kind"])
    comps += ["thread_level"] * len(opt["levels"])
    text, span = compose(assemble())
    return Rendered(text, comps, span, house.name)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You read shipbroking messages and extract them as JSON.\n"
    "category is one of: CARGO (a cargo order looking for a ship), TONNAGE (a ship open for business), "
    "TONNAGE_AND_CARGO (both in one message).\n"
    "items has one object per cargo or ship in the message.\n"
    f"Cargo fields: {', '.join(CARGO_FIELDS)}.\n"
    f"Tonnage fields: {', '.join(TONNAGE_FIELDS)}.\n"
    "Leave out fields the message does not give. Reply with JSON only, in the form "
    '{"category": "...", "items": [...]}.'
)


def to_chat(sample: dict) -> dict:
    return {"id": sample["id"], "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sample["email"]},
        {"role": "assistant", "content": json.dumps(sample["labels"], ensure_ascii=False)},
    ]}


def generate(n: int, seed: int, noise: float, start: date, pool: Pool, split: str,
             boilerplate: bool = True) -> list[dict]:
    rng = random.Random(f"{seed}-{split}")
    samples = []
    for i in range(n):
        sent = start + timedelta(days=rng.randint(0, 180))
        category, items = sample_items(rng, pool, sent)
        body, labels, spans, subject = render_body(rng, items, noise)
        r = render(rng, subject, body, sent, pool, boilerplate)
        off = r.deal_span[0]
        samples.append({"id": f"mock-{seed}-{split}-{i:06d}", "email": r.email,
                        "labels": {"category": category, "items": labels},
                        "meta": {"pool": pool.name, "house": r.house, "components": r.components,
                                 "deal_span": list(r.deal_span),
                                 "item_spans": [[s + off, e + off] for s, e in spans],
                                 "items": [it.info for it in items]}})
    return samples


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5000, help="number of emails in train+val+test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/mock", help="output directory")
    ap.add_argument("--format", choices=["raw", "chat", "both"], default="both")
    ap.add_argument("--split", default="0.8,0.1,0.1", help="train,val,test fractions")
    ap.add_argument("--n-test-iid", type=int, default=None,
                    help="size of test_iid (train-pool test set); default = size of test, 0 = skip")
    ap.add_argument("--noise", type=float, default=0.25, help="0 = clean, 1 = very messy")
    ap.add_argument("--boilerplate", choices=["realistic", "none"], default="realistic",
                    help="realistic = signatures, disclaimers, threads ... (real-like lengths); none = short emails")
    ap.add_argument("--start-date", default="2026-01-01", help="earliest email date (ISO)")
    ap.add_argument("--preview", action="store_true", help="print samples instead of writing files")
    args = ap.parse_args()

    pools = make_pools()
    start = date.fromisoformat(args.start_date)
    bp = args.boilerplate == "realistic"

    if args.preview:
        for s in generate(args.n, args.seed, args.noise, start, pools["train"], "preview", bp):
            print("=" * 78)
            print(s["email"])
            print("-" * 30, "labels", "-" * 30)
            print(json.dumps(s["labels"], indent=2, ensure_ascii=False))
        return

    fr = [float(x) for x in args.split.split(",")]
    assert len(fr) == 3 and abs(sum(fr) - 1) < 1e-6, "--split must be three fractions summing to 1"
    n_tr, n_va = int(fr[0] * args.n), int(fr[1] * args.n)
    n_te = args.n - n_tr - n_va
    n_iid = n_te if args.n_test_iid is None else args.n_test_iid
    plan = {"train": (n_tr, "train"), "val": (n_va, "heldout"), "test": (n_te, "heldout")}
    if n_iid:
        plan["test_iid"] = (n_iid, "train")
    splits = {name: generate(n, args.seed, args.noise, start, pools[p], name, bp)
              for name, (n, p) in plan.items()}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        if args.format in ("raw", "both"):
            write_jsonl(out / f"{name}.jsonl", rows)
        if args.format in ("chat", "both"):
            write_jsonl(out / f"{name}.chat.jsonl", [to_chat(r) for r in rows])

    held = pools["heldout"]
    schema = {"categories": CATEGORIES,
              "cargo": CARGO_FIELDS,
              "tonnage": TONNAGE_FIELDS,
              "cargo_types": CARGO_TYPES,
              "system_prompt": SYSTEM_PROMPT,
              "splits": {name: p for name, (_, p) in plan.items()},
              "heldout_pool": {"broker_houses": held.houses, "charterers": held.charterers,
                               "first_names": held.first, "last_names": held.last,
                               "vessel_prefix": held.v_prefix, "vessel_suffix": held.v_suffix,
                               "ports": sorted({p for ps in held.ports.values() for p in ps}
                                               - {p for ps in pools["train"].ports.values() for p in ps})},
              "generator": {"seed": args.seed, "noise": args.noise, "boilerplate": args.boilerplate,
                            "start_date": args.start_date}}
    (out / "label_schema.json").write_text(json.dumps(schema, indent=2))

    from collections import Counter
    allrows = [s for rows in splits.values() for s in rows]
    cats = Counter(s["labels"]["category"] for s in allrows)
    n_items = Counter(min(len(s["labels"]["items"]), 6) for s in allrows)
    ctypes = Counter(i["cargo_type"] for s in allrows for i in s["meta"]["items"] if i["kind"] == "cargo")
    print(f"Wrote {len(allrows)} emails to {out}/  " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()))
    print("categories:", dict(cats))
    print("items per email (6 = 6+):", dict(sorted(n_items.items())))
    print("cargo types:", dict(sorted(ctypes.items())))


if __name__ == "__main__":
    main()
