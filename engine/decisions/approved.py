"""The approved list (approved.json, contract schema 6): the exact configurations that CRITERIA A puts on it, each with its level.
Training, the exam, Demo's decision, Demo's hand-off and the bot's entry gate all ask refusal(); what is not on the list or outside
its scope is not traded. The lines of a basket are on the list together or not at all."""
import json
from pathlib import Path

from engine.learning.manifest import digest

ALL, EVERY_COIN, BUSIEST = "all markets", "all coins", "30 busiest"
PROVEN, TOGETHER, BEST = LEVELS = ("proven", "proven together", "best, not proven")
IDEAS = ("engine/learning/inventor.py",)   # the source of a rule that the AI of Discovery made
LIVE_LEAVES_OUT = ()   # Discovery ideas are eligible for Live under the same evidence rules.
BASKET = 10   # at most; fewer when three a family leaves no more


def key(line):
    return line["strategy"], line["settings_id"], line["exit"]


def checked(approved):
    """The list itself when nobody changed it, else ValueError."""
    from engine.learning.lessons import MARKETS

    lines = approved.get("lines")
    if approved.get("version") != digest({name: value for name, value in approved.items() if name != "version"}) or not isinstance(lines, list):
        raise ValueError("the approved list does not match its version")
    if (len({(*key(line), line["scope"]["market"], line["scope"]["coins"]) for line in lines}) != len(lines)
            or any(line["scope"]["market"] not in (ALL, *MARKETS) or line["scope"]["coins"] not in (EVERY_COIN, BUSIEST)
                   or line["level"] not in LEVELS for line in lines)):
        raise ValueError("the approved list has a double line, an unknown scope or an unknown level")
    baskets = [(line.get("basket"), line.get("basket_lines")) for line in lines if line["level"] == TOGETHER]
    if any(name is None or type(size) is not int or not 0 < size <= BASKET or baskets.count((name, size)) != size for name, size in baskets):
        raise ValueError("a basket on the approved list is not whole")
    return approved


def read(path):
    return checked(json.loads(Path(path).read_bytes()))


def line_of(approved, action, market, busy30):
    """(place in the list or None, why not). The narrowest scope that holds first. An unknown market or an unknown place among the busiest
    coins is outside every scope that asks for it. action["off"]: strategies the owner switched off; one of them stops its whole basket."""
    lines = (approved or {}).get("lines") or []
    mine = [(place, line) for place, line in enumerate(lines) if key(line) == key(action)]
    if not mine:
        return None, "not on the approved list"
    fits = [(line["scope"]["market"] == ALL, line["scope"]["coins"] == EVERY_COIN, place, line) for place, line in mine
            if line["scope"]["market"] in (ALL, market) and (line["scope"]["coins"] == EVERY_COIN or busy30 is True)]
    if not fits:
        return None, "outside its approved scope"
    *_, place, line = min(fits, key=lambda fit: fit[:3])
    off = action.get("off") or ()
    if line["strategy"] in off or line["level"] == TOGETHER and any(
            other["strategy"] in off for other in lines if other.get("basket") == line["basket"]):
        return None, "switched off by the owner"
    return place, None


def made_by(spec, sources):
    return bool({*sources} & {*((spec or {}).get("source") or ())})


def not_live(line):
    """Why Live leaves out a line that Demo may trade, or None."""
    return "an idea of Discovery trades in the exam and Demo only, until the owner says otherwise" if made_by(line.get("spec"), LIVE_LEAVES_OUT) else None


def refusal(approved, action, market, busy30):
    """None when this exact strategy, setting and exit may trade now, else why not. A list that somebody changed allows nothing."""
    try:
        checked(approved)
    except ValueError as error:
        return str(error)
    return line_of(approved, action, market, busy30)[1]


def live_refusal(approved, action, market, busy30):
    """Live's own question (bot.py), on a list that is still whole. "Best, not proven" may trade there too: it is disclosed when the user selects a model."""
    try:
        checked(approved)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return f"the approved list is damaged: {error}"
    return line_of(approved, action, market, busy30)[1]
