"""Extract monthly M2 levels from the Board's dated H.6 Table 1 HTML."""

import re
from calendar import month_name
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from html.parser import HTMLParser

from engine.market.board_h6_archive import yoy_pct as yoy_pct

MONTHS = {name.lower(): number for number, name in enumerate(month_name) if name}
MONTHS.update({name[:3].lower(): number for number, name in enumerate(month_name) if name})
MONTHS["sept"] = 9
UNITS = re.compile(r"Money Stock Measures\. Billions of dollars(?: unless otherwise noted)?\.", re.I)
NUMBER = r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?"
MISSING = {"", "-", "--", "---", "–", "—", "n.a.", "na", "nd"}


def compact(parts):
    return " ".join("".join(parts).split())


@dataclass
class Cell:
    tag: str
    attrs: dict
    parts: list = field(default_factory=list)
    superscripts: list = field(default_factory=list)

    @property
    def text(self):
        return compact(self.parts)

    @property
    def headers(self):
        return self.attrs.get("headers", "").split()


class TableOne(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active_table = False
        self.table_count = 0
        self.date_capture = False
        self.unit_capture = False
        self.date_parts = []
        self.unit_parts = []
        self.units = None
        self.section = None
        self.row = None
        self.cell = None
        self.superscript = False
        self.headers = []
        self.rows = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "div" and "dates" in classes:
            self.date_capture = True
        if tag == "span" and "tableunit" in classes:
            self.unit_capture = True
            self.unit_parts = []
        if tag == "table" and attrs.get("id") == "t1tg1":
            self.active_table = True
            self.table_count += 1
            self.units = compact(self.unit_parts)
        if self.active_table:
            if tag in {"thead", "tbody"}:
                self.section = tag
            elif tag == "tr":
                self.row = []
            elif tag in {"th", "td"}:
                self.cell = Cell(tag, attrs)
            elif tag == "sup":
                self.superscript = True

    def handle_endtag(self, tag):
        if tag == "div":
            self.date_capture = False
        if tag == "span":
            self.unit_capture = False
        if self.active_table:
            if tag == "sup":
                self.superscript = False
            elif tag in {"th", "td"} and self.cell is not None:
                self.row.append(self.cell)
                self.cell = None
            elif tag == "tr" and self.row:
                if self.section == "thead":
                    self.headers.extend(self.row)
                elif self.section == "tbody":
                    self.rows.append(self.row)
                self.row = None
            elif tag == "table":
                self.active_table = False
                self.section = None

    def handle_data(self, data):
        if self.date_capture:
            self.date_parts.append(data)
        if self.unit_capture:
            self.unit_parts.append(data)
        if self.cell is not None:
            (self.cell.superscripts if self.superscript else self.cell.parts).append(data)


@dataclass(frozen=True)
class Observation:
    month: date
    value: Decimal | None
    estimated: bool
    table_row_id: str
    published_text: str


def read_month(label):
    match = re.fullmatch(r"([a-z]+)\.? ([0-9]{4})", label, re.I)
    if not match or match[1].lower() not in MONTHS:
        raise ValueError(f"Unexpected Table 1 month label {label!r}")
    return date(int(match[2]), MONTHS[match[1].lower()], 1)


def unique(values, label):
    if len(values) != 1:
        raise ValueError(f"Expected one {label}, found {len(values)}")
    return values[0]


def extract_release(body, day):
    table = TableOne()
    table.feed(body.decode("utf-8-sig"))
    table.close()
    label = compact(table.date_parts)
    match = re.fullmatch(r"Release Date: ([a-z]+) ([0-9]{1,2}), ([0-9]{4})", label, re.I)
    if not match or match[1].lower() not in MONTHS:
        raise ValueError(f"Missing or invalid H.6 release date {label!r}")
    published = date(int(match[3]), MONTHS[match[1].lower()], int(match[2]))
    if published != day:
        raise ValueError(f"Dated page identifies release {published}, expected {day}")
    if table.table_count != 1 or table.active_table or not UNITS.fullmatch(table.units or ""):
        raise ValueError("Missing or unexpected H.6 Table 1 or its units")
    columns = [cell for cell in table.headers if cell.tag == "th"]
    date_header = unique([c for c in columns if c.text == "Date"], "date header")
    seasonal = unique([c for c in columns if c.text.lower() == "seasonally adjusted"], "SA header")
    day_id, sa_id = date_header.attrs["id"], seasonal.attrs["id"]
    m2 = unique([c for c in columns if c.text == "M2" and sa_id in c.headers], "SA M2 header")
    m2_id = m2.attrs["id"]
    observations = []
    seen_row_ids = set()
    seen_months = set()
    for row in table.rows:
        heading = unique([c for c in row if c.tag == "th" and day_id in c.headers], "row month")
        month = read_month(heading.text)
        row_id = heading.attrs.get("id")
        if month in seen_months or not row_id or row_id in seen_row_ids:
            raise ValueError(f"Duplicate or invalid Table 1 row {row_id!r}, {month}")
        cell = unique(
            [c for c in row if c.tag == "td" and {sa_id, m2_id, row_id}.issubset(c.headers)],
            f"SA M2 cell for {month:%Y-%m}",
        )
        suffix = compact(cell.superscripts)
        published_text = cell.text + suffix
        value_text = cell.text
        inline_estimate = bool(re.fullmatch(rf"{NUMBER}\s*e", value_text))
        estimated = inline_estimate or suffix == "e"
        if inline_estimate:
            value_text = value_text[:-1].rstrip()
        if suffix not in {"", "e"}:
            raise ValueError(f"Unknown M2 superscript {suffix!r} for {month:%Y-%m}")
        if value_text.lower() in MISSING:
            value = None
        elif re.fullmatch(NUMBER, value_text):
            value = Decimal(value_text.replace(",", ""))
            if value <= 0:
                raise ValueError(f"Non-positive M2 value for {month:%Y-%m}")
        else:
            raise ValueError(f"Unreadable M2 cell {published_text!r} for {month:%Y-%m}")
        observations.append(Observation(month, value, estimated, row_id, published_text))
        seen_row_ids.add(row_id)
        seen_months.add(month)
    if not observations:
        raise ValueError("No monthly M2 observations in Table 1")
    return sorted(observations, key=lambda obs: obs.month)
