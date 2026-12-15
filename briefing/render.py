"""브리핑 자료(collect.collect의 결과)를 메일용 HTML과 일반 텍스트로 만든다.

메일 클라이언트는 CSS 지원이 제각각이라 표(table)와 인라인 스타일만 쓴다. 상승은 빨강, 하락은 파랑(국내 관행).
외부에서 온 글(기사 제목, 종목명 등)은 모두 이스케이프하고 링크는 http/https만 허용한다.
"""
from __future__ import annotations

import html
import urllib.parse

from briefing.collect import _suspect
from briefing.mood import history_sentence
from data.market_info import Indicator, NewsItem

WEEKDAYS = "월화수목금토일"
UP, DOWN, MUTED, TEXT, BG, LINE = "#d32f2f", "#1565c0", "#6b7280", "#111827", "#ffffff", "#e5e7eb"
DISCLAIMER = ("이 메일은 공개 시세·뉴스를 자동으로 모은 참고 자료이며 투자 조언이 아닙니다. '분위기'는 과거 통계에 따른 요약이지 "
              "오늘의 예측이 아닙니다. 중요한 판단 전에는 증권사 화면과 기사 원문을 직접 확인하세요.")


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def safe_link(url: str) -> str | None:
    return url if urllib.parse.urlparse(url).scheme in ("http", "https") else None


def color(value: float | None) -> str:
    if value is None or abs(value) < 1e-12:
        return MUTED
    return UP if value > 0 else DOWN


def fmt_value(ind: Indicator) -> str:
    if ind.last is None:
        return "조회 실패"
    if ind.kind == "yield":
        return f"{ind.last:.3f}%"
    return f"{ind.last:,.1f}" if ind.kind == "fx" else f"{ind.last:,.2f}"


def fmt_change(ind: Indicator) -> str:
    if ind.last is None or ind.change is None:
        return "-"
    if _suspect(ind):
        return "⚠️ 확인 필요"
    if ind.kind == "yield":
        return f"{ind.change:+.3f}%p"
    pct = ind.change_pct
    return f"{pct:+.2%}" if pct is not None else "-"


def change_color(ind: Indicator) -> str:
    return MUTED if _suspect(ind) else color(ind.change)


def driver_text(m: dict) -> str:
    """점수에 가장 크게 기여한 지표 3개를 '나스닥 +0.31%(우호)'처럼 보여준다."""
    return ", ".join(f"{name} {chg:+.2%}({'우호' if contrib >= 0 else '부담'})" for name, contrib, chg in m["drivers"][:3])


def title_line(data: dict) -> str:
    n = data["now"]
    return f"일일 시장 브리핑 · {n:%Y-%m-%d}({WEEKDAYS[n.weekday()]}) {n:%H:%M}"


def one_line(data: dict) -> str:
    m = data["mood"]
    if m is None:
        return "간밤 해외 지표로 분위기 점수를 계산하지 못했습니다(아래 사유 참고)."
    return f"간밤 해외 지표 분위기: {m['label']}"


# ---------------- 텍스트 ----------------

def render_text(data: dict) -> str:
    L: list[str] = [title_line(data), "=" * 40, one_line(data)]
    m = data["mood"]
    if m:
        L.append(history_sentence(m))
        L.append("주된 요인: " + driver_text(m))
    L += [f"  ※ {n}" for n in data["mood_notes"]]

    def table(title: str, rows: dict[str, Indicator]):
        L.append(f"\n[{title}]")
        for label, ind in rows.items():
            suffix = f" ({ind.date:%m/%d})" if ind.date else ""
            L.append(f"  {ind.label:<14} {fmt_value(ind):>12}  {fmt_change(ind):>10}{suffix}")

    table("간밤 미국 증시(마감)", data["overnight"])
    table("미국 선물(시간외 포함)", data["futures"])
    table("환율·금리·원자재", data["macro"])
    table("어제 한국장", data["korea"])
    if data["market_lines"]:
        L.append("")
        L += [f"  - {line}" for line in data["market_lines"][:3]]
    L.append("\n[오늘 체크]")
    notes = data["calendar_notes"]
    L += [f"  - {n}" for n in notes] or ["  - 날짜로 알 수 있는 특이 일정 없음(공휴일·경제지표 일정은 자동 확인 불가 — 아래 기사 참고)"]
    items, err = data["news"].get("오늘 일정", ([], None))
    L += [f"  · {n.title} — {n.source}" for n in items] or [f"  · (일정 관련 기사 없음{': ' + err if err else ''})"]
    L.append("\n[내 보유종목]")
    if not data["holdings"]:
        L.append("  (보유종목 없음" + (f": {data['errors']['holdings']}" if "holdings" in data["errors"] else "") + ")")
    for h in data["holdings"]:
        if h["error"]:
            L.append(f"  {h['name']}: 불러오지 못함 ({h['error']})")
            continue
        parts = [f"{h['name']} {h['price']:,.0f}원 (어제 {h['day_change']:+.1%})" if h.get("day_change") is not None else f"{h['name']} {h['price']:,.0f}원"]
        if "ret" in h:
            parts.append(f"수익률 {h['ret']:+.1%}")
            parts.append("🚨 매도 규칙 도달" if h["triggered"] else f"매도선 {h['floor_price']:,.0f}원({h['rule_label']})")
        if "ma_cross_up" in h:
            parts.append("50일선>200일선" if h["ma_cross_up"] else "50일선<200일선")
        L.append("  " + " | ".join(parts))
    L.append("\n[헤드라인]")
    for topic in ("시황", "미국 증시"):
        items, err = data["news"].get(topic, ([], None))
        L.append(f" ({topic})")
        L += [f"  · {n.title} — {n.source}" for n in items] or [f"  · (기사 없음{': ' + err if err else ''})"]
    L += ["", DISCLAIMER]
    return "\n".join(L)


# ---------------- HTML ----------------

def _td(content: str, align: str = "left", style: str = "") -> str:
    return f'<td style="padding:6px 8px;border-bottom:1px solid {LINE};text-align:{align};{style}">{content}</td>'


def _section(title: str, body: str) -> str:
    return (f'<tr><td style="padding:18px 20px 4px 20px;"><div style="font-size:15px;font-weight:700;color:{TEXT};">{esc(title)}</div>'
            f'</td></tr><tr><td style="padding:0 20px;">{body}</td></tr>')


def _indicator_table(rows: dict[str, Indicator]) -> str:
    trs = []
    for ind in rows.values():
        date = f'<span style="color:{MUTED};font-size:11px;"> {ind.date:%m/%d}</span>' if ind.date else ""
        trs.append("<tr>" + _td(esc(ind.label)) + _td(esc(fmt_value(ind)), "right")
                   + _td(f'<span style="color:{change_color(ind)};font-weight:600;">{esc(fmt_change(ind))}</span>{date}', "right") + "</tr>")
    return f'<table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="font-size:13px;color:{TEXT};">{"".join(trs)}</table>'


def _news_list(items: list[NewsItem], err: str | None) -> str:
    if not items:
        return f'<div style="font-size:12px;color:{MUTED};padding:4px 0;">기사를 불러오지 못했습니다{esc(": " + err) if err else ""}.</div>'
    lis = []
    for n in items:
        link = safe_link(n.link)
        title = esc(n.title)
        label = f'<a href="{esc(link)}" style="color:{TEXT};text-decoration:none;">{title}</a>' if link else title
        lis.append(f'<li style="margin:0 0 6px 0;">{label} <span style="color:{MUTED};font-size:11px;">— {esc(n.source)}</span></li>')
    return f'<ul style="margin:4px 0 4px 18px;padding:0;font-size:13px;line-height:1.45;">{"".join(lis)}</ul>'


def _holdings_html(data: dict) -> str:
    if not data["holdings"]:
        err = data["errors"].get("holdings")
        return f'<div style="font-size:12px;color:{MUTED};">보유종목이 없거나 불러오지 못했습니다{esc(": " + err) if err else ""}.</div>'
    cards = []
    for h in data["holdings"]:
        if h["error"]:
            cards.append(f'<div style="padding:8px 0;font-size:13px;">{esc(h["name"])}: 불러오지 못함</div>')
            continue
        day = f' <span style="color:{color(h.get("day_change"))};">(어제 {h["day_change"]:+.1%})</span>' if h.get("day_change") is not None else ""
        lines = [f'<div style="font-weight:700;">{esc(h["name"])} <span style="font-weight:400;">{h["price"]:,.0f}원</span>{day}</div>']
        if "ret" in h:
            status = (f'<span style="color:{UP};font-weight:700;">🚨 매도 규칙 도달({esc(h["rule_label"])})</span>' if h["triggered"]
                      else f'매도선 {h["floor_price"]:,.0f}원 ({esc(h["rule_label"])})')
            note = "" if h["precise"] else f' <span style="color:{MUTED};">(매수일 미입력: 이익 구간 매도선이 낮게 나올 수 있음)</span>'
            lines.append(f'<div style="font-size:12px;">수익률 <span style="color:{color(h["ret"])};font-weight:600;">{h["ret"]:+.1%}</span> · {status}{note}</div>')
        if "ma_cross_up" in h:
            ma = "50일선이 200일선 위(보유 신호)" if h["ma_cross_up"] else "50일선이 200일선 아래(매도 신호)"
            lines.append(f'<div style="font-size:12px;color:{MUTED};">{ma} · 200일선 대비 {h["vs_ma200"]:+.1%}</div>')
        for n in h.get("news", [])[:1]:
            link = safe_link(n.link)
            t = esc(n.title)
            lines.append(f'<div style="font-size:12px;margin-top:2px;">📰 ' + (f'<a href="{esc(link)}" style="color:{TEXT};text-decoration:none;">{t}</a>' if link else t) + "</div>")
        cards.append(f'<div style="padding:8px 0;border-bottom:1px solid {LINE};font-size:13px;color:{TEXT};">{"".join(lines)}</div>')
    return "".join(cards)


def render_html(data: dict) -> str:
    m = data["mood"]
    head_bg = {0: "#fdecea", 1: "#fff4e5", 2: "#f3f4f6", 3: "#e8f0fe", 4: "#e3f2fd"}.get(m["bucket"] if m else 2, "#f3f4f6")
    if m:
        drivers = esc(driver_text(m))
        summary = (f'<div style="font-size:20px;font-weight:800;color:{TEXT};">{esc(one_line(data))}</div>'
                   f'<div style="font-size:12px;color:{TEXT};margin-top:6px;line-height:1.5;">{esc(history_sentence(m))}</div>'
                   f'<div style="font-size:12px;color:{MUTED};margin-top:4px;">주된 요인: {drivers}</div>')
    else:
        summary = f'<div style="font-size:16px;font-weight:700;color:{TEXT};">{esc(one_line(data))}</div>'
    notes = "".join(f'<div style="font-size:11px;color:{MUTED};margin-top:3px;">※ {esc(n)}</div>' for n in data["mood_notes"])

    market = "".join(f"<li>{esc(line)}</li>" for line in data["market_lines"][:3])
    market_html = f'<ul style="margin:6px 0 0 18px;padding:0;font-size:12px;line-height:1.5;color:{TEXT};">{market}</ul>' if market else ""

    check = "".join(f"<li>{esc(n)}</li>" for n in data["calendar_notes"]) or \
        f'<li style="color:{MUTED};">날짜로 알 수 있는 특이 일정 없음(공휴일·경제지표 일정은 자동 확인 불가)</li>'
    items, err = data["news"].get("오늘 일정", ([], None))
    check_html = (f'<ul style="margin:4px 0 4px 18px;padding:0;font-size:13px;line-height:1.5;color:{TEXT};">{check}</ul>'
                  f'<div style="font-size:11px;color:{MUTED};margin-top:6px;">일정 관련 기사</div>{_news_list(items, err)}')

    news_html = ""
    for topic in ("시황", "미국 증시"):
        its, er = data["news"].get(topic, ([], None))
        news_html += f'<div style="font-size:12px;font-weight:700;color:{MUTED};margin-top:6px;">{esc(topic)}</div>{_news_list(its, er)}'

    body = (
        f'<tr><td style="background:{head_bg};padding:18px 20px;">'
        f'<div style="font-size:12px;color:{MUTED};">{esc(title_line(data))}</div>{summary}{notes}</td></tr>'
        + _section("간밤 미국 증시(마감)", _indicator_table(data["overnight"]))
        + _section("미국 선물 (정규장 마감 후 움직임 포함)", _indicator_table(data["futures"]))
        + _section("환율·금리·원자재", _indicator_table(data["macro"]))
        + _section("어제 한국장", _indicator_table(data["korea"]) + market_html)
        + _section("오늘 체크", check_html)
        + _section("내 보유종목", _holdings_html(data))
        + _section("헤드라인", news_html)
        + f'<tr><td style="padding:18px 20px;font-size:11px;color:{MUTED};line-height:1.5;">{esc(DISCLAIMER)}</td></tr>'
    )
    return (
        '<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{esc(title_line(data))}</title></head>'
        f'<body style="margin:0;padding:0;background:#f3f4f6;">'
        f'<table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:#f3f4f6;"><tr><td align="center" style="padding:12px;">'
        f'<table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:600px;background:{BG};border-radius:8px;'
        f'font-family:-apple-system,\'Segoe UI\',\'Malgun Gothic\',sans-serif;color:{TEXT};">{body}</table>'
        '</td></tr></table></body></html>'
    )
