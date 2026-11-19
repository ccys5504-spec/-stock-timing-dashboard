"""매도 봇의 판단과 주문.

한 번의 step()이 하는 일:
  1) 정지 스위치(파일)가 있으면 아무것도 하지 않는다. 장 시간이 아니어도 쉰다.
  2) 증권사에서 보유종목을 읽고(주기적으로), 종목마다 현재가를 확인한다.
  3) 매도선(strategy/exit_rules.py의 규칙)에 닿았으면 안전 점검을 통과할 때만 시장가 매도를 낸다.

규칙 판정 순서(일봉 판정과 같은 원칙): 그 순간의 매도선은 '직전까지의 고점'으로 정하고, 닿지 않았을 때만 고점을 갱신한다.
고점은 가격으로 저장하므로, 사용자가 추가 매수해 평균 매입가가 바뀌어도 일관되게 다시 계산된다.

안전장치(모두 이 파일에서 강제): 정지 스위치 / 연속 오류 시 자동 정지 / 하루 주문 횟수·금액 상한 / 같은 종목 재주문 대기 /
미체결 매도가 남아 있으면 추가 주문 안 함 / 보유 수량·매매가능수량 초과 금지 / 비정상 시세(0원, 상·하한가 밖, 갑작스러운 급변)
무시 / 주문 중 예외가 나면 실제로 나갔을 수 있으므로 대기 시간 동안 재주문 금지.
"""
from __future__ import annotations

import datetime as dt
from typing import Callable

import requests

from trading.broker import KST, Broker, BrokerError, Position, Quote
from trading.config import BotConfig
from trading.store import BotStore

CHECK_LOG_SECONDS = 600
JUMP_CONFIRM_TOLERANCE = 0.05


def now_kst() -> dt.datetime:
    return dt.datetime.now(KST)


class SellBot:
    def __init__(self, cfg: BotConfig, broker: Broker, store: BotStore, *,
                 clock: Callable[[], dt.datetime] = now_kst, notify: Callable[[dict], None] | None = None):
        self.cfg, self.broker, self.store, self.clock = cfg, broker, store, clock
        self.notify = notify or (lambda event: None)
        self.halted = False
        self.snapshot: dict[str, dict] = {}
        self._positions: list[Position] = []
        self._positions_at: dt.datetime | None = None
        self._force_refresh = False
        self._errors = 0
        self._step_error = False
        self._stopped_logged = False
        self._last_check_log: dt.datetime | None = None
        self._events: list[dict] = []

    # ---- 기록 ----
    def _emit(self, type_: str, **fields) -> dict:
        event = {"ts": self.clock().isoformat(timespec="seconds"), "type": type_, **fields}
        self._events.append(event)
        self.store.log(event)
        self.notify(event)
        return event

    # ---- 상태 판단 ----
    def in_market_hours(self, now: dt.datetime) -> bool:
        if self.cfg.ignore_market_hours:
            return True
        return now.weekday() < 5 and self.cfg.market_open <= now.time() <= self.cfg.market_close

    def _roll_day(self, now: dt.datetime) -> None:
        today = now.date().isoformat()
        if self.store.day.get("date") != today:
            self.store.state["day"] = {"date": today, "orders": 0, "value": 0}

    def _halt(self, reason: str) -> None:
        self.halted = True
        path = self.cfg.kill_switch_path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{self.clock().isoformat()} 자동 정지: {reason}\n", encoding="utf-8")
        except OSError:
            pass
        self._emit("HALTED", reason=reason, resume="정지 파일(data/STOP_TRADING)을 지우고 봇을 다시 시작하세요.")

    # ---- 한 번의 점검 ----
    def step(self) -> list[dict]:
        self._events = []
        self._step_error = False
        if self.halted:
            return self._events
        if self.cfg.kill_switch_path.exists():
            if not self._stopped_logged:
                self._stopped_logged = True
                self._emit("STOPPED", reason=f"정지 스위치 파일이 있습니다: {self.cfg.kill_switch_path}")
            return self._events
        self._stopped_logged = False

        now = self.clock()
        if not self.in_market_hours(now):
            return self._events
        self._roll_day(now)

        try:
            self._refresh_positions(now)
        except (BrokerError, requests.RequestException) as e:
            self._error("POSITIONS", e)
        else:
            for pos in self._targets():
                try:
                    self._check_position(pos, now)
                except (BrokerError, requests.RequestException) as e:
                    self._error("CHECK", e, code=pos.code)

        self._errors = self._errors + 1 if self._step_error else 0
        if self._errors >= self.cfg.max_consecutive_errors:
            self._halt(f"증권사 호출 오류가 {self._errors}번 연속으로 났습니다.")
        self._maybe_log_check(now)
        self.store.save()
        return self._events

    def _error(self, where: str, exc: Exception, **fields) -> None:
        self._step_error = True
        self._emit("ERROR", where=where, error=f"{type(exc).__name__}: {exc}", **fields)

    def _refresh_positions(self, now: dt.datetime) -> None:
        stale = (self._positions_at is None
                 or (now - self._positions_at).total_seconds() >= self.cfg.positions_refresh_seconds)
        if not (stale or self._force_refresh):
            return
        positions = self.broker.positions()
        self._positions, self._positions_at, self._force_refresh = positions, now, False
        held = {p.code for p in positions}
        for code in list(self.store.positions):
            if code not in held:  # 더 이상 보유하지 않는 종목: 매도가 끝났거나 사용자가 정리했다
                st = self.store.positions.pop(code)
                self.snapshot.pop(code, None)
                self._emit("POSITION_CLOSED", code=code, had_order=bool(st.get("ordered_at")))

    def _targets(self) -> list[Position]:
        only, excluded = set(self.cfg.only_codes), set(self.cfg.exclude_codes)
        return [p for p in self._positions
                if (not only or p.code in only) and p.code not in excluded and p.qty > 0]

    # ---- 종목 점검 ----
    def _price_ok(self, code: str, st: dict, q: Quote) -> bool:
        if q.price <= 0:
            self._emit("SKIP_PRICE", code=code, reason="현재가가 0 이하입니다.")
            return False
        if q.upper and q.lower and not (q.lower <= q.price <= q.upper):
            self._emit("SKIP_PRICE", code=code, reason=f"현재가 {q.price:,.0f}원이 상·하한가({q.lower:,.0f}~{q.upper:,.0f}) 밖입니다.")
            return False
        last = st.get("last_price")
        if last and abs(q.price / last - 1) > self.cfg.jump_confirm_ratio:
            suspect = st.get("suspect_price")
            if suspect and abs(q.price / suspect - 1) <= JUMP_CONFIRM_TOLERANCE:
                st.pop("suspect_price", None)  # 두 번 연속 같은 가격이면 진짜 급변으로 받아들인다
                return True
            st["suspect_price"] = q.price
            self._emit("SKIP_JUMP", code=code, last=last, price=q.price, reason="시세가 갑자기 크게 변해 다음 조회에서 확인합니다.")
            return False
        st.pop("suspect_price", None)
        return True

    def _check_position(self, pos: Position, now: dt.datetime) -> None:
        q = self.broker.quote(pos.code)
        st = self.store.positions.setdefault(pos.code, {})
        if not self._price_ok(pos.code, st, q):
            return
        entry, price = pos.avg_price, q.price
        peak_price = float(st.get("peak_price") or max(price, entry))
        peak_ret = max(0.0, peak_price / entry - 1)
        floor = self.cfg.rule.floor_return(peak_ret)
        floor_price = entry * (1 + floor)
        ret = price / entry - 1
        triggered = price <= floor_price
        self.snapshot[pos.code] = {
            "code": pos.code, "name": pos.name, "qty": pos.qty, "tradable": pos.tradable_qty, "entry": entry,
            "price": price, "ret": ret, "peak_ret": peak_ret, "floor": floor, "floor_price": floor_price,
            "label": self.cfg.rule.label(floor), "triggered": triggered,
        }
        st.update(entry=entry, last_price=price, last_seen=now.isoformat(timespec="seconds"))
        if triggered:
            self._trigger(pos, st, price, floor, floor_price, ret, peak_ret, now)
        else:
            st["peak_price"] = max(peak_price, price)

    def _trigger(self, pos: Position, st: dict, price: float, floor: float, floor_price: float,
                 ret: float, peak_ret: float, now: dt.datetime) -> None:
        cfg, day = self.cfg, self.store.day
        info = dict(code=pos.code, name=pos.name, price=price, entry=pos.avg_price, ret=round(ret, 4),
                    peak_ret=round(peak_ret, 4), floor_price=round(floor_price, 2), rule=cfg.rule.label(floor))
        ordered_at = st.get("ordered_at")
        if ordered_at and (now - dt.datetime.fromisoformat(ordered_at)).total_seconds() < cfg.cooldown_seconds:
            return  # 이미 처리한 신호 — 대기 시간 동안은 같은 알림이나 주문을 반복하지 않는다

        qty = min(pos.qty, pos.tradable_qty)
        if qty <= 0:
            self._emit("SKIP_NO_QTY", **info, reason="매매가능수량이 0입니다(오늘 산 종목 등).")
            st["ordered_at"] = now.isoformat(timespec="seconds")
            return
        value = int(qty * price)

        if not cfg.send_orders:
            st["ordered_at"] = now.isoformat(timespec="seconds")
            self._emit("ORDER_DRYRUN", **info, qty=qty, value=value,
                       note="연습 모드: 주문을 보내지 않았습니다. 실제 모드였다면 시장가로 매도했을 것입니다.")
            return

        if day["orders"] >= cfg.max_orders_per_day:
            self._emit("SKIP_LIMIT", **info, reason=f"오늘 주문 횟수 상한({cfg.max_orders_per_day}회)에 도달했습니다.")
            st["ordered_at"] = now.isoformat(timespec="seconds")
            return
        if cfg.max_sell_value_per_day and day["value"] + value > cfg.max_sell_value_per_day:
            self._emit("SKIP_LIMIT", **info, reason=f"오늘 매도 금액 상한({cfg.max_sell_value_per_day:,}원)을 넘게 됩니다.")
            st["ordered_at"] = now.isoformat(timespec="seconds")
            return
        open_qty = self.broker.open_sell_qty(pos.code)
        if open_qty > 0:
            self._emit("SKIP_OPEN_ORDER", **info, open_qty=open_qty, reason="이미 낸 매도 주문이 아직 체결되지 않았습니다.")
            st["ordered_at"] = now.isoformat(timespec="seconds")
            return

        st["ordered_at"] = now.isoformat(timespec="seconds")  # 주문 중 예외가 나도 실제로 나갔을 수 있으니 먼저 대기 시간을 건다
        try:
            result = self.broker.sell_market(pos.code, qty)
        except Exception as e:  # noqa: BLE001 — 어떤 실패든 같은 주문을 서둘러 다시 내지 않는다
            self._step_error = True
            self._emit("ORDER_FAILED", **info, qty=qty, error=f"{type(e).__name__}: {e}",
                       note="실제로 주문이 나갔는지 증권사 화면에서 확인하세요. 대기 시간 동안 다시 주문하지 않습니다.")
            return
        day["orders"] += 1
        day["value"] += value
        st["ordered_qty"], st["order_no"] = qty, result.order_no
        self._force_refresh = True
        self._emit("ORDER_SENT", **info, qty=qty, value=value, order_no=result.order_no, message=result.message)

    def _maybe_log_check(self, now: dt.datetime) -> None:
        if not self.snapshot:
            return
        if self._last_check_log and (now - self._last_check_log).total_seconds() < CHECK_LOG_SECONDS:
            return
        self._last_check_log = now
        self.store.log({"ts": now.isoformat(timespec="seconds"), "type": "CHECK", "positions": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()} for s in self.snapshot.values()]})
