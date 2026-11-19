"""'이익을 가장 크게 내는 매도 규칙'을 과거 데이터로 찾되, 과최적화를 걸러내는 연구.

방법
  - 표본: 2016~ 매월 첫 거래일 시가에 그 시점 시가총액 상위 N개(상장폐지 포함, data/pit_cache)를 각각 산다. 왕복 비용 0.3%.
  - 보유 기간 H(60/120/250거래일)까지 규칙대로 팔고, 안 팔리면 H일째 종가에 판다. 팔린 뒤 돈은 현금(수익 0%)으로 둔다.
    H일 전체를 볼 수 있는 진입만 쓴다(최근 진입이 잘려서 유리/불리해지는 것을 막음).
  - 규칙 후보: (가) 고정 손절만, (나) 손절 + 트레일링(고점 대비 T% 하락 시 매도, 고점이 A%를 넘으면 시작), (다) 사용자 사다리 규칙, (라) 규칙 없음.
  - 앞 구간(2016~2020 진입)에서 평균수익이 가장 좋은 규칙을 고르고, 뒤 구간(2021~ 진입)에서 그 규칙이 어땠는지 본다.
    같은 규칙이 앞뒤 구간에서 비슷하게 좋아야 믿을 수 있다. 앞에서만 좋으면 과최적화다.

⚠️ 같은 종목·같은 날짜에 산다는 가정이라 '어떤 종목을 살지'는 평가하지 않는다. 일봉 체결 가정이라 갭하락/하한가의 실제 체결은 더 나쁠 수 있다.
전제: scripts/build_pit_dataset.py로 data/pit_cache/를 만들어 둘 것.
사용법: python scripts/exit_rule_optimize.py [종목수=30]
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

COST = 0.003
START = "2016-01-01"
SPLIT = pd.Timestamp("2021-01-01")
HORIZONS = (60, 120, 250)


def month_first_days(calendar: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(calendar, index=calendar)
    return s.groupby(calendar.to_period("M")).min().tolist()


def make_rules() -> list[tuple[str, dict]]:
    rules: list[tuple[str, dict]] = [("규칙 없음(끝까지 보유)", {"kind": "hold"})]
    for s in (0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30):
        rules.append((f"고정 손절 -{s:.0%}", {"kind": "stop", "S": s}))
    for s in (0.05, 0.10, 0.15, 0.20):
        for a in (0.05, 0.10, 0.20, 0.30):
            for t in (0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30):
                rules.append((f"손절 -{s:.0%} + 고점 +{a:.0%} 넘으면 고점대비 -{t:.0%} 트레일링",
                              {"kind": "trail", "S": s, "A": a, "T": t}))
    for s in (0.03, 0.05, 0.07, 0.10):
        rules.append((f"사다리(+5/+10/+20) 손절 -{s:.0%}", {"kind": "ladder", "S": s, "M": (0.05, 0.10, 0.20)}))
        rules.append((f"확장 사다리(+5/+10/+20/+30/+50/+100) 손절 -{s:.0%}",
                      {"kind": "ladder", "S": s, "M": (0.05, 0.10, 0.20, 0.30, 0.50, 1.00)}))
    return rules


def simulate(bars: tuple[np.ndarray, ...], entry: float, horizon: int, p: dict) -> tuple[float, int]:
    """bars = (open, high, low, close) 배열(0 이하 봉은 이미 제거됨). 반환: (비용 전 수익률, 보유일)."""
    o, h, l, c = (x[:horizon] for x in bars)
    n = len(o)
    if p["kind"] == "hold":
        return c[-1] / entry - 1, n
    peak = np.maximum.accumulate(h / entry - 1.0)
    peak_prev = np.concatenate(([0.0], np.maximum(peak[:-1], 0.0)))  # i번째 봉의 매도선은 i-1번째 봉까지의 고점으로 정한다
    if p["kind"] == "stop":
        floor_price = np.full(n, entry * (1 - p["S"]))
    elif p["kind"] == "trail":
        base = entry * (1 - p["S"])
        trail = entry * (1 + peak_prev) * (1 - p["T"])
        floor_price = np.where(peak_prev >= p["A"], np.maximum(base, trail), base)
    else:  # ladder
        floor = np.full(n, -p["S"])
        for m in sorted(p["M"]):
            floor = np.where(peak_prev >= m, m, floor)
        floor_price = entry * (1 + floor)
    gap = np.zeros(n, dtype=bool)
    gap[1:] = o[1:] <= floor_price[1:]
    hit = gap | (l <= floor_price)
    if hit.any():
        i = int(hit.argmax())
        px = o[i] if gap[i] else floor_price[i]
        return px / entry - 1, i + 1
    return c[-1] / entry - 1, n


def build_samples(price_data, meta, top_n: int, horizon: int):
    shares = dict(zip(meta["Code"], meta["Shares"]))
    cal_full = price_data["005930"].index
    calendar = cal_full[cal_full >= pd.Timestamp(START)]
    last_pos = len(cal_full) - 1
    samples = []
    for entry_day in month_first_days(calendar):
        pos = cal_full.get_loc(entry_day)
        if pos + horizon > last_pos:  # H일 전체를 못 보는 최근 진입은 뺀다
            continue
        ranked = rank_universe(price_data, cal_full[pos - 1], top_n=top_n, shares=shares)
        for code in ranked["코드"]:
            df = price_data[code]
            if entry_day not in df.index:
                continue
            w = df.iloc[df.index.get_loc(entry_day): df.index.get_loc(entry_day) + horizon]
            if len(w) < 2 or float(w["Open"].iloc[0]) <= 0:
                continue
            ok = (w["Open"] > 0) & (w["High"] > 0) & (w["Low"] > 0) & (w["Close"] > 0)  # 거래정지 등 0원 봉은 제거
            w = w[ok]
            if len(w) < 2:
                continue
            bars = tuple(w[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
            samples.append((entry_day, bars, float(bars[0][0])))
    return samples


def summarize(rets: np.ndarray, days: np.ndarray) -> dict:
    return {"n": len(rets), "mean": rets.mean(), "median": np.median(rets), "win": (rets > 0).mean(),
            "p5": np.quantile(rets, 0.05), "worst": rets.min(), "days": days.mean(),
            "ratio": rets.mean() / rets.std() if rets.std() > 0 else 0.0}


def main() -> None:
    top_n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    price_data, meta = load_cache()
    rules = make_rules()
    print(f"=== 매도 규칙 탐색: 매월 첫날 시총 상위 {top_n}개 매수, 비용 0.3%, 규칙 {len(rules)}개 ===")
    print("선택은 2016~2020년 진입분에서, 검증은 2021년 이후 진입분에서 합니다.\n")

    for horizon in HORIZONS:
        samples = build_samples(price_data, meta, top_n, horizon)
        dates = np.array([s[0] for s in samples])
        is_train = dates < SPLIT
        table = []
        for name, p in rules:
            res = np.array([simulate(b, e, horizon, p) for _, b, e in samples])
            rets, days = res[:, 0] - COST, res[:, 1]
            table.append((name, summarize(rets[is_train], days[is_train]), summarize(rets[~is_train], days[~is_train])))
        print(f"################ 최대 보유 {horizon}거래일 — 표본 앞 {is_train.sum():,} / 뒤 {(~is_train).sum():,}건 ################")
        hold = table[0]
        fmt = "{:<64} {:>8} {:>8} {:>7} {:>8} | {:>8} {:>8} {:>7} {:>8} {:>6}"
        print(fmt.format("규칙", "앞:평균", "중앙값", "승률", "최악5%", "뒤:평균", "중앙값", "승률", "최악5%", "보유일"))

        def line(name, a, b):
            print(fmt.format(name[:62], f"{a['mean']:+.2%}", f"{a['median']:+.1%}", f"{a['win']:.0%}", f"{a['p5']:+.1%}",
                             f"{b['mean']:+.2%}", f"{b['median']:+.1%}", f"{b['win']:.0%}", f"{b['p5']:+.1%}", f"{b['days']:.0f}"))
        line(*hold)
        print("-- 앞 구간 평균수익 상위 6개(그 규칙을 뒤 구간에 적용한 결과가 오른쪽) --")
        for name, a, b in sorted(table, key=lambda r: -r[1]["mean"])[:6]:
            line(name, a, b)
        print("-- 사용자 현재 규칙과 단순 손절 비교 --")
        for name, a, b in table:
            if name.startswith("사다리(+5/+10/+20) 손절 -3%") or name.startswith("고정 손절 -10%") or name.startswith("고정 손절 -20%"):
                line(name, a, b)
        tr = np.array([r[1]["mean"] for r in table[1:]])
        te = np.array([r[2]["mean"] for r in table[1:]])
        rank_corr = pd.Series(tr).rank().corr(pd.Series(te).rank())
        best_te = max(table[1:], key=lambda r: r[2]["mean"])
        print(f"앞-뒤 구간 평균수익 순위 상관: {rank_corr:+.2f} (1에 가까울수록 앞에서 좋은 규칙이 뒤에서도 좋음)")
        print(f"뒤 구간에서 가장 좋았던 규칙(사후 선택이라 참고만): {best_te[0]} → 뒤 평균 {best_te[2]['mean']:+.2%}")
        n_beat = sum(1 for r in table[1:] if r[2]["mean"] > hold[2]["mean"])
        print(f"뒤 구간에서 '규칙 없음'보다 평균이 높은 규칙: {n_beat}/{len(table) - 1}개\n")


if __name__ == "__main__":
    main()
