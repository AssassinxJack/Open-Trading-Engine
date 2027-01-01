"""What the followed signals of every line say, and which line may trade because of it (B450, CRITERIA-4.md rules 2, 3, 4 and 6). One code for training, the
exam and Demo; every number here is from that page and nobody moves it.

Every signal of a listed line is followed to its result, also one that was refused. A day counts as a whole: when each signal decided on it has its result.
settle() takes the days one after the other and then says two things. Evidence: the line's own average day after costs, long ago and lately, pulled towards 0
by how little there is, is above 0. Alarm: of one strategy in one market the days came in below what the model had said for too long; then it is off there until
its later signals earn again. Both stop new trades only. The state is plain JSON.
"""
import math
import statistics

DAY_MS, HOUR_MS = 86_400_000, 3_600_000
ALLOWANCE, CLIP = 0.50, 3.0
ALARM = ((3, 9), (5, 13), (7, 16), (14, 23))   # (longest hold in days, h): at most one false alarm a year on made-up days without drift
SCALE_LEAST, SCALE_DAYS, SCALE_FLOOR = 60, 252, 1.0
BINS, BIN_DAYS = 52, 28
SURE, UNSURE = 0.80, 0.20
LOOK_TRADES, LOOK_DAYS = 20, 8
LATE_DAYS = 15   # a day that is not whole by then is left out, by name
FOLLOWED_AT = 4 * HOUR_MS   # the results are fetched once a day, at 04:00 UTC: training and the exam know them no sooner than Demo
OFF, WEAK = "switched off: its results stayed below what was predicted", "no credible advantage after costs"


def new():
    return {"lines": {}, "pairs": {}}


def key_of(line):
    """What a line is, whatever its place on a list or the model that scored it."""
    return "|".join((line["strategy"], line["settings_id"], line["exit"], line["scope"]["coins"], line["scope"]["market"]))


def pair_of(line):
    """The alarm belongs to a strategy in a market: another setting takes it over."""
    return f"{line['strategy']}|{line['scope']['market']}"


def hold_ms(line):
    """The longest a trade of this line may run, as it is known at the entry."""
    exits = {one["id"]: one for one in (line.get("spec") or {}).get("exits", ())}
    held = exits.get(line["exit"], {}).get("hold")
    hours = 14 * 24 if held is None else float(line["params"].get(held, held))
    return int(min(hours, 14 * 24) * HOUR_MS)


def height(line):
    return next(h for days, h in ALARM if hold_ms(line) <= days * DAY_MS)


def followed(known_ms):
    """When a result that was there at known_ms is fetched: the first daily look after it."""
    return ((known_ms - FOLLOWED_AT) // DAY_MS + 1) * DAY_MS + FOLLOWED_AT


def credible(days, scale, sure, *, recovery=False):
    """Whether the average day is above 0 with this certainty: a working score, never a chance. days: [(day, its average net bps, trades)] in order. The bins of 28
    days count back from the last day, the newest weighs most; after an alarm they count from the first day on and weigh the same."""
    if not days or scale is None:
        return False
    bins, anchor = {}, days[0][0] if recovery else days[-1][0]
    for day, mean, _ in days:
        bins.setdefault(abs(day - anchor) // BIN_DAYS, []).append(mean)
    made = [(1.0 if recovery else 0.25 + 0.75 * 2.0 ** -number, math.fsum(some) / len(some)) for number, some in sorted(bins.items()) if recovery or number < BINS]
    n, whole, average = len(made), 1 + math.fsum(w for w, _ in made), math.fsum(x for _, x in made) / len(made)
    spread = (2 * scale ** 2 + math.fsum((x - average) ** 2 for _, x in made)) / (n + 1)
    return math.fsum(w * x for w, x in made) / whole - statistics.NormalDist().inv_cdf(sure) * math.sqrt(spread / whole) > 0


def _judge(mine, at_ms):
    if mine["scale"] is None and len(mine.get("scale_days", ())) >= SCALE_LEAST:
        mine["scale"] = max(SCALE_FLOOR, statistics.stdev(mine.pop("scale_days")))
        mine["scale_at"] = int(at_ms)
    mine["credible"] = credible(mine["days"], mine["scale"], SURE)


def _add(mine, day):
    if mine["scale"] is None:
        if "scale_days" not in mine:
            mine["scale_days"] = [mean for _, mean, _ in mine["days"]][-SCALE_DAYS:]
        scale_days = mine["scale_days"]
        scale_days.append(float(day[1]))
        if len(scale_days) > SCALE_DAYS:
            scale_days.pop(0)
    mine["days"].append([int(day[0]), float(day[1]), int(day[2])])
    while mine["days"][0][0] <= day[0] - BINS * BIN_DAYS:
        mine["days"].pop(0)


def put_on(state, line, past=(), *, now_ms=None):
    """A line comes on a list. past: its whole earlier days [(day, average net bps, trades)], taken the first time only; what was not followed in between is
    never filled in."""
    key = key_of(line)
    if key not in state["lines"]:
        mine = state["lines"][key] = {"scale": None, "days": [], "credible": False}
        for day in past:
            _add(mine, day)
        if mine["days"]:
            _judge(mine, ((mine["days"][-1][0] + 1) * DAY_MS if now_ms is None else now_ms) - 1)
    state["pairs"].setdefault(pair_of(line), {"part": 0.0, "off": None, "from_ms": 0, "after": {}})["line"] = key


def settle(state, line, day, net, short, trades, now_ms, *, alarm=True, decision_ms=None, h=None):
    """One whole day of a line, the days of a strategy in a market in their order. net: the average net bps of the signals decided that day; short: the average of
    predicted minus net, None when one had no prediction. now_ms: its release. decision_ms and h: first fire of the day and its original alarm class. Says "alarm"
    or "back" when that is what it brought. alarm: False for an arm that is only watched."""
    key, one = key_of(line), state["pairs"][pair_of(line)]
    mine = state["lines"][key]
    decision_ms = day * DAY_MS if decision_ms is None else decision_ms
    scale = mine["scale"] if mine.get("scale_at", -1) < decision_ms else None
    _add(mine, (day, net, trades))
    _judge(mine, now_ms)
    if not alarm:
        return None
    if one["off"] is None:
        if scale is not None and short is not None and day * DAY_MS >= one["from_ms"]:
            one["part"] = max(0.0, one["part"] + (min(max(short / scale, -CLIP), CLIP) - ALLOWANCE) / (height(line) if h is None else h))
            if one["part"] >= 1:
                one.update(off={"since_ms": int(now_ms), "looks": 1}, after={})
                return "alarm"
        return None
    if day * DAY_MS <= one["off"]["since_ms"]:   # decided before the alarm
        return None
    after, look = one["after"].setdefault(key, []), one["off"]["looks"]
    after.append([int(day), float(net), int(trades)])
    look_day = int(now_ms) // DAY_MS
    if (key == one["line"] and mine["scale"] is not None and one["off"].get("look_day") != look_day
            and len(after) >= LOOK_DAYS * 2 ** (look - 1) and sum(n for _, _, n in after) >= LOOK_TRADES):
        if credible(after, mine["scale"], 1 - UNSURE / (look * (look + 1)), recovery=True):
            one.update(part=0.0, off=None, from_ms=int(now_ms), after={})
            return "back"
        one["off"]["looks"] += 1
        one["off"]["look_day"] = look_day
    return None


def refusal(state, line):
    """None when this line may open a trade now, else why not."""
    one, mine = state["pairs"].get(pair_of(line)), state["lines"].get(key_of(line))
    if one and one["off"]:
        return OFF
    return None if mine and mine["credible"] else WEAK
