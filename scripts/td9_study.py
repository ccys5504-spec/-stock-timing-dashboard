"""톰 디마크 TD 9 단기 반등 매매법(유튜브 '매매족보')을 영상 규칙 그대로 과거 데이터로 검증한다.

영상 규칙(숫자는 조정하지 않는다):
  카운트  오늘 종가 < 4봉 전 종가 이면 +1, 아니면 0. 9가 되는 날이 TD 9.
  거르기  TD 9 종가가 카운트 시작 직전 봉(9봉 전) 종가보다 10% 이상 낮을 때만 진입.
  진입    9가 완성된 봉의 종가에 매수(영상 가정). 현실 비교용으로 '다음날 시가 매수'도 같이 본다.
  청산    종가가 10일선 위로 마감하면 그 종가에 청산. 신호 후 10봉이 지나도 못 올라오면 10봉째 종가에 정리.
  손절    종가가 위험선(9봉 중 최저 저가 - 그 봉의 고저 폭) 아래로 마감하면 손절(종가 기준).

데이터/가정: data/pit_cache(상장폐지 포함, 생존편향 없음). 편도 비용 0.15%(수수료+세금 근사).
  종목군 두 가지 — ①거래대금 상위 300(20일 평균, 매일 재계산) ②20일 평균 거래대금 3억 이상 & 주가 1,000원 이상.
  같은 종목은 보유 중에 새 신호를 받지 않는다. 상장폐지로 데이터가 끊기면 마지막 종가로 정리(낙관적일 수 있음).
비교(대조군): 'TD 카운트' 조건만 빼고 같은 조건(9봉 전보다 10% 이상 하락)으로 같은 규칙을 적용 — TD 9 카운트가 단순 급락 매수보다
  나은지 본다. 앞 구간 2016~2020 / 뒤 구간 2021~ 로 나눠 안정성을 본다(규칙을 고르지 않으므로 '선택'이 아니라 '일관성' 확인용).
⚠️ 신호는 시장 급락기에 몰려서 나오고, 동시에 여러 종목이 걸린다. 건별 평균수익은 실제 계좌 수익보다 좋아 보이기 쉬워 포트폴리오로도 본다.
사용법: python scripts/td9_study.py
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

SIDE_COST = 0.0015
START = pd.Timestamp("2016-01-01")
SPLIT = pd.Timestamp("2021-01-01")
SLOTS = 10
MAX_BARS = 30


class Panels:
    def __init__(self) -> None:
        price_data, meta = load_cache()
        self.cal = price_data["005930"].index
        codes = sorted(price_data)
        self.codes = codes
        self.meta = meta.set_index("Code")

        def wide(col: str) -> np.ndarray:
            df = pd.DataFrame({c: price_data[c][col] for c in codes}).reindex(self.cal)
            return df.to_numpy(dtype=float)

        self.O, self.H, self.L, self.C, self.V = (wide(c) for c in ("Open", "High", "Low", "Close", "Volume"))
        for name in ("O", "H", "L", "C"):
            a = getattr(self, name)
            a[a <= 0] = np.nan
        self.O = np.where(np.isnan(self.O), self.C, self.O)
        self.T, self.N = self.C.shape
        valid = ~np.isnan(self.C)
        self.last_valid = np.where(valid.any(axis=0), self.T - 1 - np.argmax(valid[::-1], axis=0), -1)
        close_df = pd.DataFrame(self.C, index=self.cal)
        self.ma = {w: close_df.rolling(w, min_periods=w).mean().to_numpy() for w in (5, 10, 20)}
        value = pd.DataFrame(np.nan_to_num(self.C) * np.nan_to_num(self.V), index=self.cal)
        self.val20 = value.rolling(20, min_periods=20).mean().to_numpy()
        rank = pd.DataFrame(self.val20, index=self.cal).rank(axis=1, ascending=False).to_numpy()
        self.universe = {
            "거래대금 상위 300": rank <= 300,
            "거래대금 3억↑·1,000원↑": (self.val20 >= 3e8) & (self.C >= 1000),
        }

    def signals(self, drop: float = 0.10, td: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """(신호 마스크 T×N, 9봉 전 대비 등락률 T×N)."""
        C = self.C
        cond = np.zeros_like(C, dtype=bool)
        cond[4:] = C[4:] < C[:-4]
        count = np.zeros_like(C, dtype=np.int16)
        for t in range(1, self.T):
            count[t] = np.where(cond[t], count[t - 1] + 1, 0)
        chg9 = np.full_like(C, np.nan)
        chg9[9:] = C[9:] / C[:-9] - 1
        with np.errstate(invalid="ignore"):
            drop_ok = chg9 <= -drop
        sig = drop_ok & (count == 9) if td else drop_ok
        sig[: 40] = False
        return sig, chg9


def simulate(p: Panels, sig: np.ndarray, chg9: np.ndarray, mask: np.ndarray, entry: str, ma_w: int = 10,
             side: float = SIDE_COST) -> pd.DataFrame:
    ma = p.ma[ma_w]
    s = sig & mask
    s[: p.cal.searchsorted(START)] = False
    ts, cs = np.nonzero(s)
    order = np.lexsort((ts, cs))
    busy = np.full(p.N, -1)
    rows = []
    for i in order:
        t, c = int(ts[i]), int(cs[i])
        if t <= busy[c]:
            continue
        lows = p.L[t - 8: t + 1, c]
        if np.isnan(lows).any() or np.isnan(p.H[t - 8: t + 1, c]).any():
            continue
        j = int(np.argmin(lows))
        jt = t - 8 + j
        risk = lows[j] - (p.H[jt, c] - p.L[jt, c])
        if entry == "close":
            if not p.V[t, c] > 0:
                continue
            prev_price = p.C[t, c]
        else:
            if t + 1 >= p.T or not p.V[t + 1, c] > 0 or np.isnan(p.O[t + 1, c]):
                continue
            prev_price = p.O[t + 1, c]
        idx, rets = [], []
        reason, ended = None, False
        for d in range(t + 1, min(p.T, t + 1 + MAX_BARS)):
            cl = p.C[d, c]
            if np.isnan(cl):
                if d > p.last_valid[c]:
                    break
                continue
            r = cl / prev_price - 1
            prev_price = cl
            idx.append(d)
            rets.append(r)
            k = d - t
            if cl < risk:
                reason, ended = "손절(위험선)", True
            elif not np.isnan(ma[d, c]) and cl > ma[d, c]:
                reason, ended = f"{ma_w}일선 위 청산", True
            elif k >= 10:
                reason, ended = "10봉째 정리", True
            if ended:
                break
        if not idx:
            continue
        if not ended:
            if p.last_valid[c] >= p.T - 1:
                continue  # 아직 끝나지 않은 매매(데이터 끝)
            reason = "상폐·거래정지"
        rets = np.array(rets)
        rets[0] -= side
        rets[-1] -= side
        busy[c] = idx[-1]
        rows.append({"t": t, "code": p.codes[c], "date": p.cal[t], "drop": chg9[t, c], "reason": reason,
                     "bars": idx[-1] - t, "ret": float(np.prod(1 + rets) - 1), "idx": np.array(idx), "path": rets,
                     "exit": idx[-1]})
    return pd.DataFrame(rows)


def trade_stats(tr: pd.DataFrame) -> str:
    if tr.empty:
        return "거래 없음"
    by_date = tr.groupby("date")["ret"].mean()
    return (f"{len(tr):>6}건 승률 {np.mean(tr.ret > 0):5.1%} 평균 {tr.ret.mean():+6.2%} 중앙 {tr.ret.median():+6.2%} "
            f"최악 {tr.ret.min():+6.1%} 보유 {tr.bars.mean():4.1f}봉 | 날짜별 평균의 평균 {by_date.mean():+6.2%}")


def split_report(label: str, tr: pd.DataFrame) -> None:
    print(f"  {label}")
    if tr.empty:
        print("    거래 없음")
        return
    print("    전체  " + trade_stats(tr))
    print("    앞 구간(~2020) " + trade_stats(tr[tr.date < SPLIT]))
    print("    뒤 구간(2021~) " + trade_stats(tr[tr.date >= SPLIT]))
    reasons = tr.reason.value_counts(normalize=True)
    print("    종료 사유  " + "  ".join(f"{k} {v:.0%}" for k, v in reasons.items()))
    for k in reasons.index:
        sub = tr[tr.reason == k]
        print(f"      - {k}: 평균 {sub.ret.mean():+.2%}, 승률 {np.mean(sub.ret > 0):.0%}")


def portfolio(p: Panels, tr: pd.DataFrame, slots: int = SLOTS) -> pd.Series:
    daily = np.zeros(p.T)
    exits: list[int] = []
    for _, row in tr.sort_values(["t", "drop"]).iterrows():
        t = int(row.t)
        exits = [e for e in exits if e > t]
        if len(exits) >= slots:
            continue
        exits.append(int(row.exit))
        np.add.at(daily, row.idx, row.path / slots)
    return pd.Series(daily, index=p.cal)


def pf_metrics(r: pd.Series) -> str:
    r = r[r.index >= START]
    parts = []
    for name, x in (("전체", r), ("앞", r[r.index < SPLIT]), ("뒤", r[r.index >= SPLIT])):
        eq = (1 + x).cumprod()
        years = len(x) / 252
        cagr = eq.iloc[-1] ** (1 / years) - 1
        mdd = (eq / eq.cummax() - 1).min()
        parts.append(f"{name} 연 {cagr:+.1%} 낙폭 {mdd:+.0%}")
    invested = float((r != 0).mean())
    return " | ".join(parts) + f" | 투입일 비중 {invested:.0%}"


def main() -> None:
    p = Panels()
    print(f"=== TD 9 매매법 검증: 영상 규칙 그대로, 편도 비용 {SIDE_COST:.2%}, 데이터 {p.cal[0].date()}~{p.cal[-1].date()}, "
          f"상장폐지 포함 {len(p.codes)}종목 ===\n")
    td_sig, chg9 = p.signals(0.10, True)
    ctl_sig, _ = p.signals(0.10, False)
    results: dict[tuple, pd.DataFrame] = {}
    for uname, mask in p.universe.items():
        for entry, ename in (("close", "신호일 종가 매수(영상 가정)"), ("open", "다음날 시가 매수(현실 보수)")):
            print(f"■ 종목군: {uname} / {ename}")
            for lab, sg in (("TD 9 (영상 규칙)", td_sig), ("대조군: 9봉 전 대비 -10%↓ 이면 매수(TD 카운트 없음)", ctl_sig)):
                tr = simulate(p, sg, chg9, mask, entry)
                results[(uname, entry, lab[:4])] = tr
                split_report(lab, tr)
            print()

    print("■ 포트폴리오로 보면(최대 동시 10종목, 한 종목 10%, 빈 칸은 현금, 신호가 겹치면 하락폭이 큰 종목 우선)")
    for uname in p.universe:
        for entry, ename in (("close", "종가 매수"), ("open", "다음날 시가")):
            for lab in ("TD 9 ", "대조군:"):
                key = (uname, entry, lab[:4])
                tr = results[key]
                if tr.empty:
                    continue
                print(f"  {uname} / {ename} / {lab.strip()}: {pf_metrics(portfolio(p, tr))}")
    print()

    print("■ 연도별 TD 9 (거래대금 상위 300 / 다음날 시가 매수)")
    tr = results[("거래대금 상위 300", "open", "TD 9")]
    if not tr.empty:
        for y, g in tr.groupby(tr.date.dt.year):
            print(f"  {y}: {len(g):>4}건 승률 {np.mean(g.ret > 0):5.1%} 평균 {g.ret.mean():+6.2%} 최악 {g.ret.min():+6.1%}")
    print()

    print("■ 비용 스트레스(편도 0.4%) — 소형주 슬리피지 가정, 거래대금 상위 300 / 다음날 시가")
    for lab, sg in (("TD 9", td_sig), ("대조군", ctl_sig)):
        tr = simulate(p, sg, chg9, p.universe["거래대금 상위 300"], "open", side=0.004)
        print(f"  {lab}: " + trade_stats(tr))
    print()

    print("■ 규칙 민감도(참고용, 고르지 않음) — 거래대금 상위 300 / 다음날 시가, 하락 조건·청산 이평 바꿔 보기")
    mask = p.universe["거래대금 상위 300"]
    for drop in (0.0, 0.05, 0.10, 0.15, 0.20):
        sg, _ = p.signals(drop, True)
        tr = simulate(p, sg, chg9, mask, "open")
        a, b = tr[tr.date < SPLIT], tr[tr.date >= SPLIT]
        print(f"  하락조건 {drop:>4.0%}: {len(tr):>5}건 평균 {tr.ret.mean():+6.2%} 승률 {np.mean(tr.ret > 0):5.1%} | "
              f"앞 {a.ret.mean():+6.2%} 뒤 {b.ret.mean():+6.2%}")
    for w in (5, 10, 20):
        tr = simulate(p, td_sig, chg9, mask, "open", ma_w=w)
        a, b = tr[tr.date < SPLIT], tr[tr.date >= SPLIT]
        print(f"  청산 {w:>2}일선: {len(tr):>5}건 평균 {tr.ret.mean():+6.2%} 승률 {np.mean(tr.ret > 0):5.1%} 보유 {tr.bars.mean():.1f}봉 | "
              f"앞 {a.ret.mean():+6.2%} 뒤 {b.ret.mean():+6.2%}")


if __name__ == "__main__":
    main()
