"""One list of market inputs. Add a row here and the table, the champion, Live, Demo and the dashboard follow.

Each row names the public source, the fetcher, when the value may be used, how often it prints, whether it is
signed with the trade, and whether it is a level or a change.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple

from engine.market.extra_inputs import GOLD_ARCHIVE, GOLD_FEATURE, GOLD_OVERLAY, M2_FILES, RESEARCH_METRICS

JOINED_MARKET_FILES = (GOLD_ARCHIVE, GOLD_OVERLAY, f"m2/{M2_FILES['us']}")
LOCAL_JOIN_FILES = JOINED_MARKET_FILES

@dataclass(frozen=True)
class InputSpec:
    name: str
    label: str
    source: str
    fetcher: str
    publish: str
    frequency: str
    sign: str          # "direction" (with the trade) or "as_is"
    kind: str          # "level" or "change"
    slot: str          # "macro" | "market" | "tail" — tail is appended after the inputs the champion already had
    group: str = "other"
    live: bool = True
    model: bool = True
    table: bool = True
    added: Optional[str] = None
    load: Optional[Callable] = None
    resolve: Optional[Callable] = None
    files: Tuple[str, ...] = ()


# Order inside a slot is the order in the champion. Macro matches the old EXTRA tail. Market matches MARKET.
REGISTRY: Tuple[InputSpec, ...] = (
    InputSpec("spx_1d_pct", "S&P 500, 1 day", "FRED SP500", "macro",
              "next NYSE session at 16:30 UTC", "1d", "direction", "change", "macro", "macro"),
    InputSpec("spx_5d_pct", "S&P 500, 5 days", "FRED SP500", "macro",
              "next NYSE session at 16:30 UTC", "1d", "direction", "change", "macro", "macro"),
    InputSpec("vix", "VIX", "FRED VIXCLS", "macro",
              "next NYSE session at 16:30 UTC", "1d", "as_is", "level", "macro", "macro"),
    InputSpec("usd_5d_pct", "USD, 5 days", "FRED DTWEXBGS", "macro",
              "Monday after the week at 21:30 UTC", "1d", "direction", "change", "macro", "macro"),
    InputSpec("fear_greed", "Fear and Greed", "alternative.me", "macro",
              "00:00 UTC of its own day", "1d", "as_is", "level", "macro", "sentiment"),
    InputSpec("etf_btc_flow_musd", "BTC ETF flow", "Farside BTC", "market",
              "12:00 UTC the day after the flow", "1d", "direction", "change", "market", "flows"),
    InputSpec("etf_eth_flow_musd", "ETH ETF flow", "Farside ETH", "market",
              "12:00 UTC the day after the flow", "1d", "direction", "change", "market", "flows"),
    InputSpec("oc_btc_active_7d_pct", "BTC active addresses, 7 days", "Coin Metrics", "market",
              "12:00 UTC the next day", "1d", "as_is", "change", "market", "flows"),
    InputSpec("btc_15_bps", "BTC, 15 minutes", "Binance BTCUSDT", "position",
              "completed minute candles", "1m", "direction", "change", "existing", "market"),
    InputSpec("funding_bps", "Perpetual funding", "Binance funding", "position",
              "published settlement", "8h", "direction", "level", "existing", "flows"),
    InputSpec("tfm_15m_bps", "TimesFM forecast", "TimesFM 15-minute forecast", "position",
              "issued before the cutoff", "15m", "direction", "change", "existing", "forecast", table=False),
    InputSpec("tfm_15m_width_bps", "TimesFM forecast width", "TimesFM 15-minute forecast", "position",
              "issued before the cutoff", "15m", "as_is", "level", "existing", "forecast", table=False),
    InputSpec("m2_us_yoy_pct", "US M2, year on year", "Federal Reserve Board H.6 Table 1", "m2",
              "the day after the vintage date", "1mo", "as_is", "change", "tail", "macro", added="2026-12-16"),
    InputSpec(GOLD_FEATURE, "Gold bid, 1 minute", "Market Data Lab and direct Dukascopy XAUUSD", "gold",
              "latest completed UTC minute with a bid price range", "1m", "as_is", "change", "research", "macro",
              live=False, model=False, files=(GOLD_ARCHIVE, GOLD_OVERLAY)),
    *(InputSpec(name, label, "Binance USD-M daily metrics", "metrics_research",
                "after the five-minute interval and a witnessed publication", "5m", "as_is", "level",
                "research", "flows", live=False, model=False, table=False)
      for name, label in zip(RESEARCH_METRICS, ("Top trader account ratio", "Top trader position ratio",
                                                "Taker buy/sell volume ratio"))),
)

GOLD_SKIPPED = "Gold is not an input for deployed models. The closed-minute bid return is evaluated in Training ablation."

REMOVED_MODEL_STEPS = ("boosters", "blend", "forest", "agents", "agent", "rppo", "sac")


def select(specs: Optional[Sequence[InputSpec]] = None, slot: Optional[str] = None, *,
           model: Optional[bool] = None, sign: Optional[str] = None) -> Tuple[InputSpec, ...]:
    out = []
    for spec in REGISTRY if specs is None else specs:
        if slot is not None and spec.slot != slot:
            continue
        if model is not None and spec.model is not model:
            continue
        if sign is not None and spec.sign != sign:
            continue
        out.append(spec)
    return tuple(out)


def names(slot: str, specs: Optional[Sequence[InputSpec]] = None) -> Tuple[str, ...]:
    return tuple(spec.name for spec in select(specs, slot, model=True))


def signed_names(slot: str, specs: Optional[Sequence[InputSpec]] = None) -> Tuple[str, ...]:
    return tuple(spec.name for spec in select(specs, slot, model=True, sign="direction"))


def as_is_names(slot: str, specs: Optional[Sequence[InputSpec]] = None) -> Tuple[str, ...]:
    return tuple(spec.name for spec in select(specs, slot, model=True, sign="as_is"))


def table_names(specs: Optional[Sequence[InputSpec]] = None) -> Tuple[str, ...]:
    return tuple(spec.name for spec in (REGISTRY if specs is None else specs) if spec.table)


def project(specs: Iterable[InputSpec]) -> Dict[str, Any]:
    """What one registry list produces: table columns, champion inputs, live keys, dashboard rows, and the
    in-position change of each live input."""
    rows = tuple(specs)
    return {
        "columns": table_names(rows),
        "model": tuple(spec.name for spec in rows if spec.model),
        "live": tuple(spec.name for spec in rows if spec.live),
        "dashboard": [dashboard_row(spec) for spec in rows],
        "changes": tuple(spec.name for spec in rows if spec.live),
    }


def dashboard_row(spec: InputSpec, importance: Optional[float] = None, fresh: Optional[bool] = None) -> Dict[str, Any]:
    row = {"key": spec.name, "label": spec.label, "group": spec.group, "importance": importance, "fresh": fresh,
           "source": spec.source, "fetcher": spec.fetcher, "publish": spec.publish, "frequency": spec.frequency,
           "sign": spec.sign, "kind": spec.kind}
    if spec.added:
        row["added"] = spec.added
    return row


def read_value(spec: InputSpec, ts: int, ctx: Dict[str, Any]) -> Optional[float]:
    """The value training and Live both use. ctx carries the series those fetchers already computed, or a test fetcher."""
    fetchers: Dict[str, Callable] = ctx.get("fetchers") or {}
    if spec.fetcher in fetchers:
        got = fetchers[spec.fetcher](ts)
        value = got.get(spec.name) if isinstance(got, dict) else None
        return value if isinstance(value, (int, float)) else None
    if spec.fetcher == "macro":
        value = (ctx.get("macro_values") or {}).get(spec.name)
    elif spec.fetcher == "market":
        value = (ctx.get("market_values") or {}).get(spec.name)
    elif spec.fetcher == "m2":
        value = (ctx.get("m2_values") or {}).get(spec.name)
    else:
        value = None
    return float(value) if isinstance(value, (int, float)) and value == value else None


def change_since(spec: InputSpec, entry: Optional[float], now: Optional[float]) -> Optional[float]:
    """How this input moved since the entry. A level and a change both use now minus entry. Unknown stays unknown."""
    if entry is None or now is None or entry != entry or now != now:
        return None
    return float(now) - float(entry)


def flow(spec: InputSpec, ts: int, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """One input through the table, the champion, Live and the dashboard, including the change since entry."""
    view = project((spec,))
    value = read_value(spec, ts, ctx)
    return {"column": spec.name in view["columns"], "model": spec.name in view["model"],
            "live": spec.name in view["live"], "value": value, "dashboard": view["dashboard"][0]["key"],
            "change_since_entry": change_since(spec, ctx.get("entry"), value)}


def _macro(src, ts, xi):
    return xi.macro_values(src.get("macro") or {}, ts)


def _market(src, ts, xi):
    etf, chain = src.get("market") or ({}, {})
    btc, eth = xi.etf_values(etf, ts)
    return {"etf_btc_flow_musd": btc, "etf_eth_flow_musd": eth,
            "oc_btc_active_7d_pct": xi.onchain_values(chain, ts)[2]}


def _m2(src, ts, xi):
    us, ea, jp, global_usd = xi.m2_values(src.get("m2"), ts)
    return {"m2_us_yoy_pct": us, "m2_ea_yoy_pct": ea, "m2_jp_yoy_pct": jp,
            "m2_global_usd_yoy_pct": global_usd}


def _gold(src, ts, xi):
    return {GOLD_FEATURE: xi.gold_value(src.get("gold"), ts)}


def _metrics_research(src, ts, xi):
    return xi.metric_research_values(src.get("metrics_research"), ts)


FETCHERS = {"macro": _macro, "market": _market, "m2": _m2, "gold": _gold, "metrics_research": _metrics_research}


def sources(data, xi, *, training=False) -> dict:
    """Load decision sources. Training also loads research inputs."""
    loaded = {"m2": xi.m2(data)}
    if training:
        loaded["gold"] = xi.gold(data)
    for spec in REGISTRY:
        if (training or spec.live) and spec.load and spec.fetcher not in loaded:
            loaded[spec.fetcher] = spec.load(data)
    return loaded


def snapshot(src: Dict[str, Any], ts: int, xi: Any, *, live=False) -> Dict[str, float]:
    """Resolve each source once at the decision boundary and omit unavailable or stale observations."""
    values = {}
    fetched = {}
    for spec in REGISTRY:
        if live and not spec.live:
            continue
        if spec.resolve is not None:
            value = spec.resolve(src.get(spec.fetcher), ts)
            if type(value) in (int, float) and isfinite(value):
                values[spec.name] = float(value)
            continue
        if spec.fetcher not in fetched:
            fetch = (src.get("fetchers") or {}).get(spec.fetcher)
            adapter = FETCHERS.get(spec.fetcher)
            fetched[spec.fetcher] = fetch(ts) if fetch else adapter(src, ts, xi) if adapter else {}
        value = fetched[spec.fetcher].get(spec.name)
        if value is None:
            value = (src.get("registry") or {}).get(spec.name)
        if type(value) in (int, float) and isfinite(value):
            values[spec.name] = float(value)
    return values


def changes(entry: Dict[str, float], current: Dict[str, float]) -> Dict[str, float]:
    return {spec.name: change_since(spec, entry[spec.name], current[spec.name])
            for spec in REGISTRY if spec.live and spec.name in entry and spec.name in current}


def public_rows() -> list:
    return [{k: v for k, v in asdict(spec).items() if k not in ("load", "resolve", "files")} for spec in REGISTRY]


def write_freshness(path, cutoff: int, snapshots: list) -> None:
    from engine.learning.learned_loop import write

    if snapshots:
        observed = {spec.name: sum(spec.name in snapshot and isfinite(snapshot[spec.name]) for snapshot in snapshots)
                    for spec in REGISTRY if spec.live}
        write(path, {"observed_ms": cutoff, "markets": len(snapshots), "available": observed})


def position_snapshot(extra: Optional[dict], forecast: Optional[dict], cutoff: int, price: float) -> dict:
    """The market snapshot plus a forecast issued by the cutoff and valid at it."""
    known = {spec.name for spec in REGISTRY if spec.live}
    out = {k: v for k, v in (extra or {}).items() if k in known and type(v) in (int, float) and isfinite(v)}
    if not isinstance(forecast, dict) or forecast.get("error"):
        return out
    issued, target = forecast.get("made_ms"), forecast.get("target_ms")
    lo, close, hi = (forecast.get(key) for key in ("lo", "close", "hi"))
    if (type(issued) is int and type(target) is int and 0 < issued <= cutoff < target and price > 0
            and all(type(v) in (int, float) and isfinite(v) for v in (lo, close, hi)) and lo <= close <= hi):
        out["tfm_15m_bps"] = (close / price - 1) * 10_000
        out["tfm_15m_width_bps"] = (hi - lo) / (2 * price) * 10_000
    return out
