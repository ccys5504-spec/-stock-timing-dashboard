"""간밤 해외 지표를 한 숫자('분위기 점수')로 합치고, 과거에 그 구간이었던 날 코스피가 어땠는지 함께 보여준다.

점수 = 지표 4개(S&P500·나스닥·필라델피아 반도체 등락률, VIX 등락률)를 각각 '앞 구간(2016~2020) 하루 변동폭'으로 나눈 값의 합이고,
VIX는 올랐을 때 증시에 부담이라 부호를 뒤집는다. 원/달러는 점수에서 뺐다: 개별 상관이 가장 약하고(-0.12) 5개 점수보다 4개 점수가 앞뒤
구간 모두 같거나 나았다. 상수는 scripts/overnight_study.py가 출력한 값이다.

과거 성적(2021~2026-12, 앞 구간 경계 적용)은 같은 스크립트의 결과를 그대로 옮긴 것이다. 방향 적중률은 시초 갭 약 76%, 당일 약 64%였고
점수가 높은 구간일수록 당일 상승 비율이 높았다. **과거에 그랬다는 통계이지 오늘을 보장하지 않는다.**
"""
from __future__ import annotations

SD = {"S&P500": 0.01255, "나스닥": 0.01384, "반도체(SOX)": 0.01941, "VIX": 0.09029}
SIGN = {"S&P500": 1, "나스닥": 1, "반도체(SOX)": 1, "VIX": -1}
CUTS = (-1.563, -0.106, 0.850, 2.292)  # 하위20% | 20~40 | 40~60 | 60~80 | 상위20%
REQUIRED = ("S&P500", "나스닥", "반도체(SOX)")  # 이 셋 중 하나라도 없으면(휴장·오류) 점수를 내지 않는다

LABELS = ("약세 신호", "다소 약세", "중립", "다소 강세", "강세 신호")
# (시초 갭 평균, 당일 평균, 당일 상승 비율) — 뒤 구간(2021~) 실측, scripts/overnight_study.py
HISTORY = (
    (-0.0073, -0.0078, 0.32),
    (-0.0002, -0.0015, 0.49),
    (0.0023, 0.0022, 0.57),
    (0.0034, 0.0015, 0.60),
    (0.0089, 0.0093, 0.77),
)


def bucket_of(score: float) -> int:
    return sum(score > c for c in CUTS)


def mood(changes: dict[str, float | None]) -> dict | None:
    """changes: 지표 이름 -> 등락률(0.012 = +1.2%). 필수 지표가 없으면 None.

    반환: {"score", "bucket", "label", "history": (갭, 당일, 상승비율), "drivers": [(이름, 기여도(+우호/-부담), 등락률)...]}
    """
    if any(changes.get(name) is None for name in REQUIRED):
        return None
    drivers = []
    for name, sd in SD.items():
        value = changes.get(name)
        if value is None:
            continue  # VIX가 비면 그 항목만 0으로 둔다
        drivers.append((name, value / sd * SIGN[name], value))
    score = sum(d[1] for d in drivers)
    bucket = bucket_of(score)
    drivers.sort(key=lambda d: -abs(d[1]))
    return {"score": score, "bucket": bucket, "label": LABELS[bucket], "history": HISTORY[bucket], "drivers": drivers}


def history_sentence(m: dict) -> str:
    gap, day, up = m["history"]
    return (f"2021년 이후 이 구간에 해당한 날의 코스피는 시초 갭 평균 {gap:+.2%}, 당일 등락 평균 {day:+.2%}, "
            f"당일 상승한 날 {up:.0%}였습니다(전체 평균 상승 비율은 약 54%). 과거 통계이며 오늘을 보장하지 않습니다.")
