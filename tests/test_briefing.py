"""일일 브리핑: 점수·날짜·오류 격리·렌더링(이스케이프). 네트워크와 실제 보유종목은 쓰지 않는다."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from briefing import collect as C
from briefing import mood as M
from briefing import render as R
from data.market_info import KST, Indicator, NewsItem

WED = dt.datetime(2026, 12, 16, 8, 30, tzinfo=KST)  # 수요일 → 직전 미국 마감일 = 화요일 12/15


def ind(label, symbol, kind, last, prev, date=dt.date(2026, 12, 15), error=None):
    return Indicator(label, symbol, kind, last=last, prev=prev, date=date, error=error)


def make_fetch(overrides=None, default_date=dt.date(2026, 12, 15)):
    base = {"US500": (1.01, 1.0), "IXIC": (1.015, 1.0), "DJI": (1.005, 1.0), "^SOX": (1.02, 1.0), "VIX": (0.95, 1.0)}

    def fetch(label, symbol, kind):
        if overrides and symbol in overrides:
            v = overrides[symbol]
            return v if isinstance(v, Indicator) else ind(label, symbol, kind, *v)
        last, prev = base.get(symbol, (100.0, 100.0))
        return ind(label, symbol, kind, last * 100, prev * 100, default_date)
    return fetch


def price_frame(n=400, start=100.0, drift=0.001):
    idx = pd.bdate_range(end="2026-12-15", periods=n)
    close = start * (1 + drift) ** np.arange(n)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1000}, index=idx)


def news(title="뉴스", link="https://example.com/a", source="언론"):
    return NewsItem(title, source, link, None)


def run_collect(**kw):
    args = dict(now=WED, fetch=make_fetch(), news_fn=lambda topics: {k: ([news(f"{k} 기사")], None) for k in topics},
                holdings_loader=lambda: [], ohlcv=lambda c: price_frame(), name_of=lambda c: f"종목{c}",
                kospi_df=lambda: price_frame(400, 5000, 0.0))
    args.update(kw)
    return C.collect(**args)


# ---- 날짜 ----------------------------------------------------------------------------------

@pytest.mark.parametrize("day,expected", [(dt.date(2026, 12, 16), dt.date(2026, 12, 15)),   # 수 → 화
                                          (dt.date(2026, 12, 14), dt.date(2026, 12, 11)),   # 월 → 금
                                          (dt.date(2026, 12, 15), dt.date(2026, 12, 14))])
def test_previous_weekday(day, expected):
    assert C.previous_weekday(day) == expected


def test_second_thursday_and_calendar_notes():
    assert C.second_thursday(2026, 12) == dt.date(2026, 12, 10)
    assert any("옵션 만기" in n and "분기" in n for n in C.calendar_notes(dt.date(2026, 12, 10)))
    assert any("옵션 만기" in n and "분기" not in n for n in C.calendar_notes(dt.date(2026, 11, 12)))
    assert C.calendar_notes(dt.date(2026, 12, 16)) == []


# ---- 점수 ----------------------------------------------------------------------------------

def test_mood_bucket_monotonic_with_strength():
    weak = M.mood({"S&P500": -0.02, "나스닥": -0.03, "반도체(SOX)": -0.04, "VIX": 0.15})
    mid = M.mood({"S&P500": 0.0, "나스닥": 0.0, "반도체(SOX)": 0.0, "VIX": 0.0})
    strong = M.mood({"S&P500": 0.015, "나스닥": 0.02, "반도체(SOX)": 0.03, "VIX": -0.08})
    assert (weak["bucket"], mid["bucket"], strong["bucket"]) == (0, 2, 4)
    assert weak["label"] == "약세 신호" and strong["label"] == "강세 신호"
    assert weak["history"][2] < mid["history"][2] < strong["history"][2]  # 과거 당일 상승 비율도 단조


def test_vix_rise_hurts_and_missing_required_gives_none():
    base = {"S&P500": 0.0, "나스닥": 0.0, "반도체(SOX)": 0.0}
    assert M.mood({**base, "VIX": 0.2})["score"] < M.mood({**base, "VIX": -0.2})["score"]
    assert M.mood({"S&P500": 0.01, "나스닥": None, "반도체(SOX)": 0.01, "VIX": 0.0}) is None
    assert M.mood({**base})["bucket"] == 2  # VIX가 없어도 계산은 된다


def test_history_sentence_says_it_is_not_a_guarantee():
    text = M.history_sentence(M.mood({"S&P500": 0, "나스닥": 0, "반도체(SOX)": 0, "VIX": 0}))
    assert "보장하지 않습니다" in text


# ---- 수집 ----------------------------------------------------------------------------------

def test_collect_normal_day_has_mood_and_sections():
    data = run_collect()
    assert data["mood"] is not None and data["mood_notes"] == []
    assert set(data["overnight"]) == {"S&P500", "나스닥", "다우", "반도체(SOX)", "VIX"}
    assert data["market_lines"] and data["errors"] == {}
    assert set(data["news"]) == {"시황", "미국 증시", "오늘 일정"}


def test_stale_us_data_disables_mood_with_reason():
    data = run_collect(fetch=make_fetch(default_date=dt.date(2026, 12, 14)))  # 미국 휴장 등으로 하루 묵은 값
    assert data["mood"] is None
    assert any("휴장" in n or "지연" in n for n in data["mood_notes"])


def test_absurd_move_is_excluded_not_trusted():
    data = run_collect(fetch=make_fetch({"^SOX": (0.8, 1.0)}))  # 하루 -20%
    assert data["mood"] is None and any("비정상" in n for n in data["mood_notes"])
    assert "확인 필요" in R.fmt_change(data["overnight"]["반도체(SOX)"])


def test_one_failing_section_does_not_break_the_briefing():
    def boom(topics):
        raise RuntimeError("뉴스 서버 오류")

    def bad_holdings():
        raise RuntimeError("지스트 오류")

    data = run_collect(news_fn=boom, holdings_loader=bad_holdings, kospi_df=lambda: (_ for _ in ()).throw(ValueError("x")))
    assert set(data["errors"]) == {"news", "holdings", "market"}
    assert data["mood"] is not None
    html = R.render_html(data)
    text = R.render_text(data)
    assert "일일 시장 브리핑" in html and "일일 시장 브리핑" in text


def test_holdings_row_has_rule_and_ma_state_and_isolates_errors():
    holdings = [{"종목코드": "5930", "수량": 1, "매입단가": 100.0, "매수일": "2026-12-01"},
                {"종목코드": "000660", "수량": 1, "매입단가": 100.0}]

    def ohlcv(code):
        if code == "000660":
            raise RuntimeError("시세 오류")
        return price_frame()

    data = run_collect(holdings_loader=lambda: holdings, ohlcv=ohlcv)
    ok, bad = data["holdings"]
    assert ok["code"] == "005930" and ok["error"] is None and ok["precise"] is True
    assert "ret" in ok and "ma_cross_up" in ok and ok["ma_cross_up"] is True  # 우상향 합성 시세
    assert bad["error"] and "시세 오류" in bad["error"]
    assert ok["news"] and ok["news"][0].title.startswith("종목")


def test_falling_stock_triggers_rule():
    df = price_frame(400, 100.0, 0.0)
    df.iloc[-1, df.columns.get_loc("Low")] = 50.0
    df.iloc[-1, df.columns.get_loc("Close")] = 60.0
    data = run_collect(holdings_loader=lambda: [{"종목코드": "1", "수량": 1, "매입단가": 100.0, "매수일": "2026-12-01"}],
                       ohlcv=lambda c: df)
    assert data["holdings"][0]["triggered"] is True
    assert "매도 규칙 도달" in R.render_text(data) and "매도 규칙 도달" in R.render_html(data)


# ---- 렌더링 --------------------------------------------------------------------------------

def test_external_text_is_escaped_and_bad_links_dropped():
    evil = [news("<script>alert(1)</script> & 제목", "javascript:alert(1)", "<b>언론</b>"),
            news("정상 기사", "https://example.com/x?a=1&b=2")]
    data = run_collect(news_fn=lambda topics: {k: (evil, None) for k in topics},
                       name_of=lambda c: "<img src=x onerror=alert(1)>",
                       holdings_loader=lambda: [{"종목코드": "5930", "수량": 1, "매입단가": 100.0}])
    html = R.render_html(data)
    assert "<script>" not in html and "<img src=x" not in html and "<b>언론</b>" not in html
    assert "javascript:" not in html
    assert 'href="https://example.com/x?a=1&amp;b=2"' in html
    assert "&lt;script&gt;" in html


def test_html_has_all_sections_and_disclaimer_and_korean_color_convention():
    data = run_collect()
    html = R.render_html(data)
    for title in ("간밤 미국 증시", "미국 선물", "환율·금리·원자재", "어제 한국장", "오늘 체크", "내 보유종목", "헤드라인"):
        assert title in html
    assert "투자 조언이 아닙니다" in html
    assert R.color(0.01) == R.UP and R.color(-0.01) == R.DOWN and R.color(0) == R.MUTED


def test_text_render_without_mood_explains_why():
    data = run_collect(fetch=make_fetch(default_date=dt.date(2026, 12, 14)))
    text = R.render_text(data)
    assert "계산하지 못했습니다" in text
