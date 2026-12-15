"""브리핑에 들어갈 자료를 모은다. 각 구역은 독립적으로 실패해도 나머지는 그대로 나오도록 오류를 구역 안에 담는다.

외부 호출(지표/뉴스/보유종목/시세)은 모두 인자로 바꿔 끼울 수 있어서, 테스트는 네트워크 없이 돌린다.
"""
from __future__ import annotations

import calendar
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from briefing.mood import mood
from data.market_info import KST, Indicator, NewsItem, fetch_indicator, fetch_news_topics

OVERNIGHT = [("S&P500", "S&P 500", "US500", "index"), ("나스닥", "나스닥", "IXIC", "index"),
             ("다우", "다우존스", "DJI", "index"), ("반도체(SOX)", "필라델피아 반도체", "^SOX", "index"),
             ("VIX", "VIX(공포지수)", "VIX", "vol")]
FUTURES = [("ES", "S&P500 선물", "ES=F", "index"), ("NQ", "나스닥 선물", "NQ=F", "index")]
MACRO = [("원/달러", "원/달러", "USD/KRW", "fx"), ("달러인덱스", "달러인덱스", "DX-Y.NYB", "index"),
         ("미10년", "미국 10년 금리", "US10YT", "yield"), ("WTI", "WTI 유가(선물)", "CL=F", "commodity"),
         ("금", "금(선물)", "GC=F", "commodity")]
KOREA = [("코스피", "코스피", "KS11", "index"), ("코스닥", "코스닥", "KQ11", "index")]

SUSPECT_MOVE = {"vol": 0.35}  # 종류별로 하루에 이 이상 움직이면 데이터 오류로 의심(기본 12%)
DEFAULT_SUSPECT_MOVE = 0.12
MAX_HOLDINGS = 8
TOPICS = {"시황": ("코스피 시황", 2), "미국 증시": ("뉴욕증시 마감", 1), "오늘 일정": ("오늘 증시 일정 경제지표 발표", 1)}
NEWS_PER_TOPIC = {"시황": 4, "미국 증시": 3, "오늘 일정": 3}


def previous_weekday(day: dt.date) -> dt.date:
    """day보다 이전의 가장 가까운 평일(월요일 아침이면 금요일). 한국 시각 아침에 알 수 있는 가장 최근 미국 마감일이다."""
    d = day - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def second_thursday(year: int, month: int) -> dt.date:
    first = dt.date(year, month, 1)
    first_thu = first + dt.timedelta(days=(3 - first.weekday()) % 7)
    return first_thu + dt.timedelta(days=7)


def calendar_notes(today: dt.date) -> list[str]:
    """날짜만으로 알 수 있는 일정. 공휴일·경제지표 발표는 자동으로 알 수 없어 넣지 않는다(아래 '오늘 일정' 기사로 보완)."""
    notes = []
    if today == second_thursday(today.year, today.month):
        quarterly = today.month in (3, 6, 9, 12)
        notes.append("오늘은 옵션 만기일입니다" + (" (분기 선물·옵션 동시 만기, 장 막판 변동성이 커질 수 있음)." if quarterly else "."))
    last_day = calendar.monthrange(today.year, today.month)[1]
    if today.day >= last_day - 2 and today.weekday() < 5 and today.month == 12:
        notes.append("연말입니다(배당락·결산 관련 수급 변동에 유의).")
    elif today.day == 1:
        notes.append("월초입니다(전월 수출입 통계 등 월간 지표가 발표되는 때가 많습니다).")
    return notes


def _suspect(ind: Indicator) -> bool:
    pct = ind.change_pct
    return pct is not None and abs(pct) > SUSPECT_MOVE.get(ind.kind, DEFAULT_SUSPECT_MOVE)


def fetch_indicators(specs, fetch: Callable[..., Indicator] = fetch_indicator) -> dict[str, Indicator]:
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda s: fetch(s[1], s[2], s[3]), specs))
    return {spec[0]: ind for spec, ind in zip(specs, results)}


def _mood_inputs(over: dict[str, Indicator], expected_us: dt.date) -> tuple[dict, list[str]]:
    """점수에 쓸 등락률과, 점수를 못 내거나 일부 뺀 이유."""
    notes: list[str] = []
    changes: dict[str, float | None] = {}
    for key in ("S&P500", "나스닥", "반도체(SOX)", "VIX"):
        ind = over.get(key)
        if ind is None or ind.change_pct is None:
            changes[key] = None
            notes.append(f"{key} 값을 불러오지 못했습니다.")
        elif ind.date != expected_us:
            changes[key] = None
            notes.append(f"{key}의 최근 값이 {ind.date:%m/%d}자입니다(미국 휴장이거나 데이터 지연, 기대 마감일 {expected_us:%m/%d}).")
        elif _suspect(ind):
            changes[key] = None
            notes.append(f"{key} 등락률 {ind.change_pct:+.1%}가 비정상적으로 커서 데이터 오류로 보고 제외했습니다.")
        else:
            changes[key] = ind.change_pct
    return changes, notes


def holdings_section(holdings: list[dict], ohlcv: Callable, name_of: Callable, news: dict) -> list[dict]:
    from strategy.exit_rules import evaluate_holding  # 늦은 import: 무거운 모듈을 쓸 때만
    rows = []
    for h in holdings[:MAX_HOLDINGS]:
        code = str(h.get("종목코드", "")).strip().zfill(6)
        row: dict = {"code": code, "name": (name_of(code) if name_of else None) or code, "error": None}
        try:
            df = ohlcv(code)
            close = df["Close"][df["Close"] > 0]
            row["price"] = float(close.iloc[-1])
            row["day_change"] = float(close.iloc[-1] / close.iloc[-2] - 1) if len(close) > 1 else None
            row["date"] = close.index[-1].date()
            entry = float(h.get("매입단가") or 0)
            if entry > 0:
                ev = evaluate_holding(df, entry, h.get("매수일") or None)
                row.update(entry=entry, ret=ev["last_return"], triggered=ev["triggered"], floor_price=ev["floor_price"],
                           rule_label=ev["label"], precise=ev["precise"], peak_return=ev["peak_return"])
            ma50, ma200 = close.rolling(50).mean().iloc[-1], close.rolling(200).mean().iloc[-1]
            if ma50 == ma50 and ma200 == ma200:  # NaN이 아니면
                row["ma_cross_up"] = bool(ma50 > ma200)
                row["vs_ma200"] = float(close.iloc[-1] / ma200 - 1)
        except Exception as e:  # noqa: BLE001 — 한 종목 실패가 브리핑 전체를 막지 않게
            row["error"] = f"{type(e).__name__}: {e}"
        row["news"] = news.get(f"종목:{row['name']}", ([], None))[0][:1]
        rows.append(row)
    return rows


def collect(now: dt.datetime | None = None, *, fetch: Callable[..., Indicator] = fetch_indicator,
            news_fn: Callable = fetch_news_topics, holdings_loader: Callable | None = None,
            ohlcv: Callable | None = None, name_of: Callable | None = None, kospi_df: Callable | None = None) -> dict:
    now = now or dt.datetime.now(KST)
    today = now.date()
    expected_us = previous_weekday(today)
    out: dict = {"now": now, "today": today, "expected_us": expected_us, "errors": {}}

    over = fetch_indicators(OVERNIGHT, fetch)
    fut = fetch_indicators(FUTURES, fetch)
    macro = fetch_indicators(MACRO, fetch)
    kor = fetch_indicators(KOREA, fetch)
    out.update(overnight=over, futures=fut, macro=macro, korea=kor)

    changes, notes = _mood_inputs(over, expected_us)
    out["mood"] = mood(changes)
    out["mood_notes"] = notes

    try:
        from strategy.market_state import describe_market
        if kospi_df is None:
            from data.fetch import fetch_ohlcv
            kospi_df = lambda: fetch_ohlcv("KS11", years=2)  # noqa: E731
        out["market_lines"] = describe_market(kospi_df())["lines"]
    except Exception as e:  # noqa: BLE001
        out["market_lines"], out["errors"]["market"] = [], f"{type(e).__name__}: {e}"

    holdings: list[dict] = []
    try:
        if holdings_loader is None:
            from data.fetch import load_holdings as holdings_loader
        holdings = list(holdings_loader())
    except Exception as e:  # noqa: BLE001
        out["errors"]["holdings"] = f"{type(e).__name__}: {e}"
    if name_of is None:
        from data.fetch import resolve_stock_name as name_of
    if ohlcv is None:
        from data.fetch import fetch_ohlcv as _f
        ohlcv = lambda c: _f(c, years=2)  # noqa: E731
    names = []
    for h in holdings[:MAX_HOLDINGS]:
        code = str(h.get("종목코드", "")).strip().zfill(6)
        try:
            names.append(name_of(code) or code)
        except Exception:  # noqa: BLE001
            names.append(code)
    topics = dict(TOPICS)
    for n in names:
        topics[f"종목:{n}"] = (n, 2)
    try:
        news = news_fn(topics)
    except Exception as e:  # noqa: BLE001
        news, out["errors"]["news"] = {}, f"{type(e).__name__}: {e}"
    out["news"] = {k: (v[0][:NEWS_PER_TOPIC[k]], v[1]) for k, v in news.items() if k in NEWS_PER_TOPIC}
    out["holdings"] = holdings_section(holdings, ohlcv, name_of, news)
    out["calendar_notes"] = calendar_notes(today)
    return out
