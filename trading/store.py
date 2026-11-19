"""봇의 상태(종목별 고점 가격, 마지막 주문 시각, 오늘 주문 횟수)와 활동 기록을 파일로 남긴다.

상태 파일이 있어야 봇을 껐다 켜도(또는 컴퓨터가 재부팅돼도) 고점과 "이미 주문 냈음"을 기억해서 같은 주문을 두 번 내지 않는다.
경로가 None이면 메모리에만 두는 시험용으로 동작한다.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


class BotStore:
    def __init__(self, state_path: Path | None = None, log_path: Path | None = None):
        self.state_path, self.log_path = state_path, log_path
        self.state: dict = {"positions": {}, "day": {"date": "", "orders": 0, "value": 0}}
        self.events: list[dict] = []  # 시험·화면용으로 이번 실행의 기록을 메모리에도 둔다
        if state_path and Path(state_path).exists():
            try:
                loaded = json.loads(Path(state_path).read_text(encoding="utf-8"))
                self.state["positions"] = dict(loaded.get("positions", {}))
                self.state["day"] = dict(loaded.get("day", self.state["day"]))
            except (OSError, ValueError):
                # 상태 파일이 깨졌으면 새로 시작한다. 고점을 잃으면 매도선이 낮아질 수 있으니 반드시 기록으로 남긴다.
                self.log({"type": "STATE_RESET", "reason": "상태 파일을 읽을 수 없어 새로 시작합니다."})

    @property
    def positions(self) -> dict:
        return self.state["positions"]

    @property
    def day(self) -> dict:
        return self.state["day"]

    def save(self) -> None:
        if self.state_path:
            _atomic_write(Path(self.state_path), json.dumps(self.state, ensure_ascii=False, indent=1))

    def log(self, event: dict) -> None:
        self.events.append(event)
        if self.log_path:
            p = Path(self.log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
