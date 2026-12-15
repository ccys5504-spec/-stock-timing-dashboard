"""간밤 해외 지표가 다음 날 코스피 시초가·당일 방향을 얼마나 설명하는지 재 본다(일일 브리핑에 무엇을 넣을지 정하려는 용도).

정렬: 한국 거래일 D에 대해 '미국 거래일 < D' 중 가장 최근 하루의 마감 등락률을 붙인다(미국 마감은 한국 시각 다음 날 새벽 6시경).
설명하려는 값: (1) 시초 갭 = 코스피 D일 시가 / D-1일 종가 - 1, (2) D일 종가 등락률.
지표: S&P500, 나스닥, 필라델피아 반도체(^SOX), VIX 등락, 달러지수·원/달러(한국 D-1 종가 기준 등락 — 간밤 미국장 시간대 환율은 제외).
평가: 상관계수, 방향 일치율(지표 부호 == 코스피 부호), 앞 구간(~2020)에서 만든 단순 점수의 뒤 구간(2021~) 방향 적중률.
⚠️ 과거에 연동이 있었다는 뜻이지 앞날을 보장하지 않는다. 일 단위 방향은 원래 50%에 가깝다.
"""
from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _pyarrow_compat  # noqa: F401,E402

import FinanceDataReader as fdr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

START = "2015-06-01"
SPLIT = pd.Timestamp("2021-01-01")


def closes(symbol: str) -> pd.Series:
    s = fdr.DataReader(symbol, START)["Close"].dropna()
    return s[s > 0]


def main() -> None:
    kospi = fdr.DataReader("KS11", START)[["Open", "Close"]].dropna()
    kospi = kospi[(kospi > 0).all(axis=1)]
    prev_close = kospi["Close"].shift(1)
    k = pd.DataFrame({"gap": kospi["Open"] / prev_close - 1, "day": kospi["Close"] / prev_close - 1}).dropna()
    k = k[k.index >= "2016-01-01"]
    bad_open = (k["gap"].abs() > 0.08).mean()
    print(f"코스피 표본 {len(k):,}일 (시가 데이터 이상치 비율 {bad_open:.2%}: 갭 ±8% 초과)")
    k = k[k["gap"].abs() <= 0.08]

    us = {name: closes(sym).pct_change().dropna() for name, sym in
          (("S&P500", "US500"), ("나스닥", "IXIC"), ("반도체(SOX)", "^SOX"), ("VIX", "VIX"))}
    kr = {name: closes(sym).pct_change().dropna() for name, sym in (("원/달러(전일)", "USD/KRW"),)}

    df = k.copy()
    for name, s in us.items():  # 한국 날짜 D보다 이전인 가장 최근 미국 거래일 값
        merged = pd.merge_asof(df[[]].reset_index().rename(columns={"index": "Date"}).sort_values("Date"),
                               s.rename(name).reset_index().rename(columns={"index": "Date"}).sort_values("Date"),
                               on="Date", allow_exact_matches=False)
        df[name] = merged.set_index("Date")[name]
    for name, s in kr.items():  # 한국 D-1 종가 기준 환율 등락(D일 아침에 알 수 있는 값)
        df[name] = s.shift(1).reindex(df.index)
    df = df.dropna()
    print(f"분석 표본 {len(df):,}일, 기간 {df.index[0].date()} ~ {df.index[-1].date()}\n")

    feats = ["S&P500", "나스닥", "반도체(SOX)", "VIX", "원/달러(전일)"]
    print(f"{'지표':<14}{'상관(갭)':>9}{'방향일치(갭)':>12}{'상관(당일)':>11}{'방향일치(당일)':>13}")
    for f in feats:
        sign_f = np.sign(df[f])
        sgn = -1 if f in ("VIX", "원/달러(전일)") else 1  # VIX·환율 상승은 증시에 보통 부담이므로 부호를 뒤집어 비교
        agree_gap = ((sign_f * sgn) == np.sign(df["gap"])).mean()
        agree_day = ((sign_f * sgn) == np.sign(df["day"])).mean()
        print(f"{f:<14}{df[f].corr(df['gap']):>9.2f}{agree_gap:>12.1%}{df[f].corr(df['day']):>11.2f}{agree_day:>13.1%}")

    # 단순 점수: 표준화한 지표의 합(VIX·환율은 부호 반전). 앞 구간에서 표준편차를 정하고 뒤 구간에 적용.
    tr, te = df[df.index < SPLIT], df[df.index >= SPLIT]
    sd = tr[feats].std()
    sign = pd.Series({"S&P500": 1, "나스닥": 1, "반도체(SOX)": 1, "VIX": -1, "원/달러(전일)": -1})

    def score(frame: pd.DataFrame) -> pd.Series:
        return (frame[feats] / sd * sign).sum(axis=1)

    print("\n단순 점수(지표 5개를 앞 구간 변동폭으로 표준화해 합산, VIX·환율은 부호 반전)")
    for name, frame in (("앞 구간(~2020)", tr), ("뒤 구간(2021~)", te)):
        s = score(frame)
        for target in ("gap", "day"):
            label = "시초 갭" if target == "gap" else "당일 등락"
            print(f"  {name} {label}: 상관 {s.corr(frame[target]):+.2f}, 방향 적중 {(np.sign(s) == np.sign(frame[target])).mean():.1%}")
    s_te = score(te)
    hi, lo = s_te.quantile(0.8), s_te.quantile(0.2)
    print(f"\n뒤 구간에서 점수 상위 20% vs 하위 20% 날의 평균 (표본 각 {int((s_te >= hi).sum())}일)")
    for target, label in (("gap", "시초 갭"), ("day", "당일 등락")):
        print(f"  {label}: 상위 {te.loc[s_te >= hi, target].mean():+.2%} / 하위 {te.loc[s_te <= lo, target].mean():+.2%} / 전체 {te[target].mean():+.2%}")
    print(f"  당일 상승 비율: 상위 {(te.loc[s_te >= hi, 'day'] > 0).mean():.1%} / 하위 {(te.loc[s_te <= lo, 'day'] > 0).mean():.1%} / 전체 {(te['day'] > 0).mean():.1%}")
    # 비교: 환율을 뺀 4개 지표 점수 (환율은 개별 상관이 가장 약하고, 한국 낮 시간에 이미 반영된 값이라 중복일 수 있다)
    feats4 = [f for f in feats if f != "원/달러(전일)"]

    def score4(frame: pd.DataFrame) -> pd.Series:
        return (frame[feats4] / sd[feats4] * sign[feats4]).sum(axis=1)

    print("\n[비교] 환율 제외 4개 지표 점수")
    for name, frame in (("앞 구간", tr), ("뒤 구간", te)):
        s4 = score4(frame)
        print(f"  {name}: 시초 갭 적중 {(np.sign(s4) == np.sign(frame['gap'])).mean():.1%} (5개 {(np.sign(score(frame)) == np.sign(frame['gap'])).mean():.1%}),"
              f" 당일 적중 {(np.sign(s4) == np.sign(frame['day'])).mean():.1%} (5개 {(np.sign(score(frame)) == np.sign(frame['day'])).mean():.1%}),"
              f" 당일 상관 {s4.corr(frame['day']):+.3f} (5개 {score(frame).corr(frame['day']):+.3f})")
    cuts4 = [score4(tr).quantile(q) for q in (0.2, 0.4, 0.6, 0.8)]
    s4_te = score4(te)
    q4 = pd.cut(s4_te, bins=[-np.inf, *cuts4, np.inf], labels=["하위20%", "20~40%", "40~60%", "60~80%", "상위20%"])
    print("  [4개 지표] 5분위 경계(앞 구간):", [round(float(c), 3) for c in cuts4])
    for lab in q4.cat.categories:
        m_ = q4 == lab
        print(f"    {lab:<7} {int(m_.sum()):>4}일 | 시초 갭 평균 {te.loc[m_, 'gap'].mean():+.2%} | 당일 평균 {te.loc[m_, 'day'].mean():+.2%} | 당일 상승 {(te.loc[m_, 'day'] > 0).mean():.0%}")

    # 일일 브리핑(briefing/mood.py)이 쓰는 상수: 앞 구간 표준편차와 앞 구간 점수의 5분위 경계
    s_tr = score(tr)
    cuts = [s_tr.quantile(q) for q in (0.2, 0.4, 0.6, 0.8)]
    print("\n[브리핑 상수] 표준편차(앞 구간):", {k_: round(float(v), 5) for k_, v in sd.items()})
    print("[브리핑 상수] 점수 5분위 경계(앞 구간):", [round(float(c), 3) for c in cuts])
    bins = [-np.inf, *cuts, np.inf]
    q_te = pd.cut(s_te, bins=bins, labels=["하위20%", "20~40%", "40~60%", "60~80%", "상위20%"])
    print("뒤 구간 구간별 성적(앞 구간 경계 적용):")
    for lab in q_te.cat.categories:
        m = q_te == lab
        print(f"  {lab:<7} {int(m.sum()):>4}일 | 시초 갭 평균 {te.loc[m, 'gap'].mean():+.2%} | 당일 평균 {te.loc[m, 'day'].mean():+.2%} | 당일 상승 {(te.loc[m, 'day'] > 0).mean():.0%}")
    big = te["gap"].abs() >= 0.01
    print(f"\n시초 갭이 ±1% 이상 난 날: {big.mean():.1%} (그날 점수 방향이 갭 방향과 같은 비율 {(np.sign(s_te[big]) == np.sign(te.loc[big, 'gap'])).mean():.1%})")


if __name__ == "__main__":
    main()
