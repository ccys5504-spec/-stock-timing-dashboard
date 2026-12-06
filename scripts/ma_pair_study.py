"""이동평균선 2개(단기선/장기선)만 쓰는 매매의 효과를 과거 데이터로 본다.

규칙: 단기 이평이 장기 이평 위에 있으면 보유(골든크로스 후), 아래로 내려가면 전량 매도하고 현금(데드크로스). 매수/매도 신호는
장 마감 후 종가로 계산하고 다음 날 시가에 체결한다고 가정한다. 편도 비용 0.15%(왕복 0.3%).

종목군: 매월 첫날 그 시점 시가총액 상위 N개(상장폐지 포함, data/pit_cache). 보유 중이던 종목이 상위권에서 빠지면 팔고, 새로 들어오면
신호가 있을 때만 산다. 종목마다 동일 비중(1/N)이고 신호가 없으면 그 몫은 현금(수익 0%).
비교 대상: 같은 종목군을 신호 없이 항상 보유(월 단위 구성 변경, 같은 비용).

과최적화 방지: 2016~2020에서 조합을 고르고, 2021~ 구간에서 그 조합이 어땠는지 본다.
⚠️ 이평선 조합이 '종목 선택'을 대신하지는 않는다. 일봉 체결 가정이라 갭 등 실제 체결은 더 나쁠 수 있다.
사용법: python scripts/ma_pair_study.py [종목수=30]
"""
from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _pyarrow_compat  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio_pit_backtest import load_cache  # noqa: E402
from strategy.momentum import rank_universe  # noqa: E402

SIDE_COST = 0.0015
START = pd.Timestamp("2016-01-01")
SPLIT = pd.Timestamp("2021-01-01")
SHORTS = (3, 5, 10, 20, 30, 50)
LONGS = (10, 20, 30, 60, 100, 120, 150, 200)


def month_first_days(calendar: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(calendar, index=calendar)
    return s.groupby(calendar.to_period("M")).min().tolist()


def build_panels(price_data, meta, top_n: int):
    shares = dict(zip(meta["Code"], meta["Shares"]))
    cal_full = price_data["005930"].index
    calendar = cal_full[cal_full >= START]
    firsts = month_first_days(calendar)
    member_sets: list[tuple[pd.Timestamp, pd.Timestamp, list[str]]] = []
    for i, day in enumerate(firsts):
        nxt = firsts[i + 1] if i + 1 < len(firsts) else calendar[-1] + pd.Timedelta(days=1)
        prev = cal_full[cal_full.get_loc(day) - 1]
        codes = list(rank_universe(price_data, prev, top_n=top_n, shares=shares)["코드"])
        member_sets.append((day, nxt, codes))
    codes_all = sorted({c for *_, cs in member_sets for c in cs})
    # 이평 계산을 위해 2016년 이전 데이터도 포함해서 달력 전체로 맞춘다
    def wide(col: str) -> pd.DataFrame:
        df = pd.DataFrame({c: price_data[c][col] for c in codes_all}).reindex(cal_full)
        return df.where(df > 0)  # 거래정지 등 0원 봉은 결측으로
    close, open_ = wide("Close"), wide("Open")
    open_ = open_.fillna(close)
    member = pd.DataFrame(False, index=cal_full, columns=codes_all)
    for start, end, codes in member_sets:
        member.loc[(member.index >= start) & (member.index < end), codes] = True
    return close, open_, member


def run_strategy(close, open_, member, signal: np.ndarray | None, top_n: int) -> pd.Series:
    """signal(T,N bool) None이면 항상 보유. 반환: 일별 포트폴리오 수익률(종목 동일 비중 1/top_n, 나머지 현금)."""
    C, O = close.to_numpy(), open_.to_numpy()
    M = member.to_numpy()
    s = np.ones_like(M, dtype=bool) if signal is None else signal
    target = np.zeros_like(M, dtype=bool)
    target[1:] = s[:-1] & M[:-1] & ~np.isnan(C[:-1])  # t-1 종가 기준 판단 → t일 시가에 체결
    prev = np.zeros_like(target)
    prev[1:] = target[:-1]
    enter, exit_ = target & ~prev, ~target & prev
    prevC = np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]])
    cc = np.nan_to_num(C / prevC - 1.0)
    ent_ret = np.nan_to_num(C / O - 1.0)
    ext_ret = np.nan_to_num(O / prevC - 1.0)
    day = np.where(target & prev, cc, np.where(enter, ent_ret, np.where(exit_, ext_ret, 0.0)))
    day = day - SIDE_COST * (enter | exit_)
    return pd.Series(day.sum(axis=1) / top_n, index=close.index), float(enter.sum()), float(M.sum())


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / years) - 1
    mdd = (eq / eq.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0
    return {"cagr": cagr, "mdd": mdd, "sharpe": sharpe, "total": eq.iloc[-1] - 1}


def main() -> None:
    top_n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    price_data, meta = load_cache()
    close, open_, member = build_panels(price_data, meta, top_n)
    in_range = close.index >= START
    mas = {w: close.rolling(w, min_periods=w).mean().to_numpy() for w in sorted(set(SHORTS) | set(LONGS))}

    def split(r: pd.Series):
        r = r[in_range]
        return r[r.index < SPLIT], r[r.index >= SPLIT], r

    bh, *_ = run_strategy(close, open_, member, None, top_n)
    b_tr, b_te, b_all = (metrics(x) for x in split(bh))
    print(f"=== 이평선 2개 매매 연구: 시총 상위 {top_n}개 동일비중, 편도 비용 {SIDE_COST:.2%}, 신호 다음날 시가 체결 ===")
    print(f"앞 구간 2016~2020 / 뒤 구간 2021~{close.index[-1].date()} (뒤 구간은 코스피 급등기가 포함돼 있음)\n")
    print(f"[항상 보유(신호 없음)] 앞 연 {b_tr['cagr']:+.1%} 낙폭 {b_tr['mdd']:+.1%} 샤프 {b_tr['sharpe']:.2f} | "
          f"뒤 연 {b_te['cagr']:+.1%} 낙폭 {b_te['mdd']:+.1%} 샤프 {b_te['sharpe']:.2f}\n")

    rows = []
    for sh in SHORTS:
        for lg in LONGS:
            if sh >= lg:
                continue
            sig = mas[sh] > mas[lg]
            r, enters, member_days = run_strategy(close, open_, member, sig, top_n)
            tr, te, al = (metrics(x) for x in split(r))
            rows.append({"pair": (sh, lg), "tr": tr, "te": te, "al": al,
                         "trades_per_yr": enters / (member_days / 252) if member_days else 0.0})

    def matrix(key: str, field: str, title: str):
        print(title)
        print("단기\\장기 " + "".join(f"{lg:>8}" for lg in LONGS))
        for sh in SHORTS:
            cells = []
            for lg in LONGS:
                hit = next((x for x in rows if x["pair"] == (sh, lg)), None)
                cells.append(f"{hit[key][field]:>8.1%}" if hit else f"{'':>8}")
            print(f"{sh:>8}  " + "".join(cells))
        print()

    matrix("tr", "cagr", "앞 구간(2016~2020) 연수익률(CAGR)")
    matrix("te", "cagr", "뒤 구간(2021~) 연수익률(CAGR)")
    matrix("te", "mdd", "뒤 구간(2021~) 최대낙폭")

    fmt = "{:<10} {:>9} {:>8} {:>6} | {:>9} {:>8} {:>6} {:>10}"
    print("앞 구간 샤프 상위 8개 조합과 그 조합의 뒤 구간 결과 (+ 기준: 항상 보유)")
    print(fmt.format("단기/장기", "앞:연수익", "낙폭", "샤프", "뒤:연수익", "낙폭", "샤프", "연매수횟수"))
    for x in sorted(rows, key=lambda x: -x["tr"]["sharpe"])[:8]:
        print(fmt.format(f"{x['pair'][0]}/{x['pair'][1]}", f"{x['tr']['cagr']:+.1%}", f"{x['tr']['mdd']:+.0%}",
                         f"{x['tr']['sharpe']:.2f}", f"{x['te']['cagr']:+.1%}", f"{x['te']['mdd']:+.0%}",
                         f"{x['te']['sharpe']:.2f}", f"{x['trades_per_yr']:.1f}"))
    print(fmt.format("항상 보유", f"{b_tr['cagr']:+.1%}", f"{b_tr['mdd']:+.0%}", f"{b_tr['sharpe']:.2f}",
                     f"{b_te['cagr']:+.1%}", f"{b_te['mdd']:+.0%}", f"{b_te['sharpe']:.2f}", "-"))
    tr_s = pd.Series([x["tr"]["sharpe"] for x in rows]).rank()
    te_s = pd.Series([x["te"]["sharpe"] for x in rows]).rank()
    print(f"\n앞-뒤 구간 샤프 순위 상관: {tr_s.corr(te_s):+.2f}")
    best_te = max(rows, key=lambda x: x["te"]["sharpe"])
    print(f"뒤 구간 샤프 최고(사후 선택, 참고만): {best_te['pair'][0]}/{best_te['pair'][1]} 샤프 {best_te['te']['sharpe']:.2f}"
          f" 연 {best_te['te']['cagr']:+.1%} 낙폭 {best_te['te']['mdd']:+.0%}")
    n_beat_sh = sum(1 for x in rows if x["te"]["sharpe"] > b_te["sharpe"])
    n_beat_ret = sum(1 for x in rows if x["te"]["cagr"] > b_te["cagr"])
    n_beat_dd = sum(1 for x in rows if x["te"]["mdd"] > b_te["mdd"])
    print(f"뒤 구간에서 항상 보유보다 샤프가 높은 조합 {n_beat_sh}/{len(rows)}, 수익률이 높은 조합 {n_beat_ret}/{len(rows)}, 낙폭이 작은 조합 {n_beat_dd}/{len(rows)}")


if __name__ == "__main__":
    main()
