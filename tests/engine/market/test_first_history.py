"""A new PC has no ETF file: the page's whole history counts from the next noon, the newest days wait until they are whole."""
import datetime as dt
from types import SimpleNamespace

from engine.market import feature_live, market_wide


def page(days, funds):
    row = lambda cells: "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"   # noqa: E731
    return SimpleNamespace(text="<table>" + row(["Date", *funds, "Total"]) + "".join(row([f"{d:%d %b %Y}", *cells]) for d, cells in days) + "</table>")


def test_etf_flows_begin_with_nothing(tmp_path, monkeypatch):
    today = dt.date(2026, 12, 31)
    now = [market_wide.ms(today.isoformat()) + 20 * market_wide.HOUR]
    days = [(today - dt.timedelta(days=back), ["10.0", "(4.0)", "6.0"]) for back in range(30, 0, -1)]
    days[-1] = (days[-1][0], ["12.0", "-", "12.0"])   # one fund has not told yet
    monkeypatch.setattr(market_wide, "ROOT", tmp_path)
    monkeypatch.setattr(feature_live, "LIVE", tmp_path / "live")
    monkeypatch.setattr(feature_live, "now_ms", lambda: now[0])
    monkeypatch.setattr(market_wide, "get", lambda url: page(days, ["IBIT", "FBTC"] if "bitcoin" in url else ["ETHA", "ETHE"]))
    read = lambda: {r["ts_ms"]: r for r in feature_live.store.read("etf", "farside_btc_flows", root=tmp_path).to_pylist()}   # noqa: E731

    feature_live.etf_flows()
    first = read()
    assert len(first) == 27 and max(first) < now[0] - 4 * market_wide.DAY
    assert all(r["known_ms"] == market_wide.day_late(t) for t, r in first.items())

    now[0] += market_wide.HOUR
    feature_live.etf_flows()   # the hour after: the days that are whole, known from now on
    second = read()
    assert {t: second[t] for t in first} == first
    assert len(second) == 29 and {r["known_ms"] for t, r in second.items() if t not in first} == {now[0]}
