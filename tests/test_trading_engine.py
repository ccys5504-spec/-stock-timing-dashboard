"""매도 봇 엔진: 가짜 증권사와 가짜 시계로 규칙·안전장치를 검증한다. 실제 서버/돈은 전혀 쓰지 않는다."""
import dataclasses
import datetime as dt
import json

import pytest

from strategy.exit_rules import ExitRule
from trading.broker import KST, BrokerError, OrderResult, Position, Quote
from trading.config import BotConfig
from trading.engine import SellBot
from trading.store import BotStore

MON_10AM = dt.datetime(2026, 11, 16, 10, 0, 0, tzinfo=KST)  # 2026-11-16은 월요일


class Clock:
    def __init__(self, start=MON_10AM):
        self.t = start

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += dt.timedelta(seconds=seconds)


class FakeBroker:
    def __init__(self, positions, prices):
        self._positions = list(positions)
        self.prices = dict(prices)          # code -> price 또는 Quote
        self.sell_calls = []
        self.open_qty = {}
        self.sell_error = None
        self.quote_error = None
        self.position_calls = 0

    def positions(self):
        self.position_calls += 1
        return list(self._positions)

    def quote(self, code):
        if self.quote_error:
            raise self.quote_error
        p = self.prices[code]
        return p if isinstance(p, Quote) else Quote(code, float(p))

    def open_sell_qty(self, code):
        return self.open_qty.get(code, 0)

    def sell_market(self, code, qty):
        if self.sell_error:
            raise self.sell_error
        self.sell_calls.append((code, qty))
        self._positions = [p for p in self._positions if p.code != code]  # 시장가라 바로 체결된 것으로
        return OrderResult("0000001", "매도주문이 완료되었습니다.")


def pos(code="005930", qty=10, tradable=None, avg=100.0, name="삼성전자"):
    return Position(code, name, qty, qty if tradable is None else tradable, avg, None)


def make_cfg(tmp_path, **kw):
    base = dict(send_orders=True, kill_switch_path=tmp_path / "STOP", state_path=None, log_path=None,
                cooldown_seconds=600, positions_refresh_seconds=60)
    base.update(kw)
    return dataclasses.replace(BotConfig(), **base)


def make_bot(tmp_path, broker, clock=None, store=None, **cfg_kw):
    clock = clock or Clock()
    cfg = make_cfg(tmp_path, **cfg_kw)
    store = store or BotStore(cfg.state_path, cfg.log_path)
    return SellBot(cfg, broker, store, clock=clock), clock


def types(events):
    return [e["type"] for e in events]


# ---- 규칙 ----------------------------------------------------------------------------------

def test_no_order_while_price_stays_above_stop(tmp_path):
    broker = FakeBroker([pos()], {"005930": 98.5})  # -1.5%
    bot, _ = make_bot(tmp_path, broker)
    assert bot.step() == [] and broker.sell_calls == []
    assert bot.snapshot["005930"]["triggered"] is False
    assert bot.snapshot["005930"]["floor_price"] == pytest.approx(97.0)


def test_initial_stop_loss_sells_whole_tradable_quantity_at_market(tmp_path):
    broker = FakeBroker([pos(qty=10)], {"005930": 96.9})
    bot, _ = make_bot(tmp_path, broker)
    events = bot.step()
    assert types(events) == ["ORDER_SENT"]
    assert broker.sell_calls == [("005930", 10)]
    assert events[0]["rule"] == "손절 -3%" and events[0]["order_no"] == "0000001"


def test_profit_floor_ratchets_up_and_sells_on_pullback(tmp_path):
    broker = FakeBroker([pos()], {"005930": 100})
    bot, clock = make_bot(tmp_path, broker)
    for price in (103, 106, 112, 112):            # 고점 +12% -> 매도선 +10% (매도선은 직전까지의 고점 기준이라 한 번 더 점검)
        broker.prices["005930"] = price
        clock.advance(20)
        assert bot.step() == []
    snap = bot.snapshot["005930"]
    assert snap["floor"] == pytest.approx(0.10) and snap["floor_price"] == pytest.approx(110.0)
    broker.prices["005930"] = 111                  # 아직 매도선 위 -> 대기
    clock.advance(20)
    assert bot.step() == [] and not broker.sell_calls
    broker.prices["005930"] = 109.5                # 매도선(110) 아래 -> 매도
    clock.advance(20)
    events = bot.step()
    assert types(events) == ["ORDER_SENT"] and events[0]["rule"] == "이익 보호 +10%"


def test_floor_never_drops_and_peak_survives_restart(tmp_path):
    state = tmp_path / "state.json"
    broker = FakeBroker([pos()], {"005930": 112})
    bot, clock = make_bot(tmp_path, broker, state_path=state)
    bot.step()                                      # 고점 112 기록
    assert json.loads(state.read_text(encoding="utf-8"))["positions"]["005930"]["peak_price"] == 112

    # 봇을 껐다 켠 상황: 새 객체가 상태 파일에서 고점을 이어받아야 한다
    broker.prices["005930"] = 108                   # +8%: 고점이 +12%였으니 매도선은 +10%(110) -> 매도
    bot2, _ = make_bot(tmp_path, broker, clock=clock, state_path=state)
    assert types(bot2.step()) == ["ORDER_SENT"]


def test_average_price_change_after_extra_buy_is_handled(tmp_path):
    broker = FakeBroker([pos(avg=100)], {"005930": 112})
    bot, clock = make_bot(tmp_path, broker)
    bot.step()                                      # 고점가 112
    broker._positions = [pos(avg=105)]              # 사용자가 추가 매수해 평균 매입가가 105로 바뀜
    clock.advance(61)                               # 보유종목 새로 읽는 주기 경과
    broker.prices["005930"] = 111
    assert bot.step() == []
    snap = bot.snapshot["005930"]
    assert snap["entry"] == 105 and snap["peak_ret"] == pytest.approx(112 / 105 - 1)  # 가격 기준 고점을 새 평균가로 다시 환산


# ---- 연습 모드 ------------------------------------------------------------------------------

def test_dry_run_never_calls_sell_and_does_not_repeat_within_cooldown(tmp_path):
    broker = FakeBroker([pos()], {"005930": 90})
    bot, clock = make_bot(tmp_path, broker, send_orders=False)
    assert types(bot.step()) == ["ORDER_DRYRUN"]
    clock.advance(20)
    assert bot.step() == []                         # 같은 신호를 매번 다시 알리지 않는다
    clock.advance(700)
    assert types(bot.step()) == ["ORDER_DRYRUN"]    # 대기 시간이 지나면 한 번 더 알린다
    assert broker.sell_calls == []


# ---- 안전장치 -------------------------------------------------------------------------------

def test_kill_switch_file_stops_everything(tmp_path):
    (tmp_path / "STOP").write_text("stop")
    broker = FakeBroker([pos()], {"005930": 50})
    bot, clock = make_bot(tmp_path, broker)
    assert types(bot.step()) == ["STOPPED"]
    clock.advance(20)
    assert bot.step() == [] and broker.sell_calls == [] and broker.position_calls == 0
    (tmp_path / "STOP").unlink()                    # 파일을 지우면 다시 동작
    clock.advance(20)
    assert types(bot.step()) == ["ORDER_SENT"]


def test_outside_market_hours_and_weekend_do_nothing(tmp_path):
    broker = FakeBroker([pos()], {"005930": 50})
    for when in (dt.datetime(2026, 11, 16, 8, 59, tzinfo=KST), dt.datetime(2026, 11, 16, 15, 25, tzinfo=KST),
                 dt.datetime(2026, 11, 14, 11, 0, tzinfo=KST)):  # 토요일
        bot, _ = make_bot(tmp_path, broker, clock=Clock(when))
        assert bot.step() == []
    assert broker.sell_calls == [] and broker.position_calls == 0


def test_cooldown_prevents_duplicate_order_when_position_remains(tmp_path):
    class StickyBroker(FakeBroker):                  # 매도 후에도 잔고에 남아 있는(체결 지연) 증권사
        def sell_market(self, code, qty):
            self.sell_calls.append((code, qty))
            return OrderResult("1", "ok")

    broker = StickyBroker([pos()], {"005930": 90})
    bot, clock = make_bot(tmp_path, broker)
    assert types(bot.step()) == ["ORDER_SENT"]
    for _ in range(5):
        clock.advance(60)
        bot.step()
    assert len(broker.sell_calls) == 1               # 대기 시간 동안 다시 주문하지 않았다
    clock.advance(600)
    bot.step()
    assert len(broker.sell_calls) == 2               # 대기 시간이 지나도 계속 남아 있으면 다시 시도


def test_open_sell_order_blocks_new_order(tmp_path):
    broker = FakeBroker([pos()], {"005930": 90})
    broker.open_qty["005930"] = 10
    bot, _ = make_bot(tmp_path, broker)
    assert types(bot.step()) == ["SKIP_OPEN_ORDER"] and broker.sell_calls == []


def test_order_exception_assumes_order_may_have_gone_out(tmp_path):
    broker = FakeBroker([pos()], {"005930": 90})
    broker.sell_error = TimeoutError("응답 없음")
    bot, clock = make_bot(tmp_path, broker)
    events = bot.step()
    assert types(events) == ["ORDER_FAILED"] and "증권사 화면에서 확인" in events[0]["note"]
    broker.sell_error = None
    clock.advance(30)
    assert bot.step() == [] and broker.sell_calls == []  # 대기 시간 동안 같은 주문을 서둘러 다시 내지 않는다


def test_daily_order_count_limit(tmp_path):
    codes = ["000001", "000002", "000003"]
    broker = FakeBroker([pos(c, name=c) for c in codes], {c: 90 for c in codes})
    bot, _ = make_bot(tmp_path, broker, max_orders_per_day=2)
    events = bot.step()
    assert types(events).count("ORDER_SENT") == 2 and types(events).count("SKIP_LIMIT") == 1
    assert len(broker.sell_calls) == 2


def test_daily_value_limit_blocks_but_reports(tmp_path):
    broker = FakeBroker([pos(qty=100)], {"005930": 90})   # 9,000원어치
    bot, _ = make_bot(tmp_path, broker, max_sell_value_per_day=5_000)
    events = bot.step()
    assert types(events) == ["SKIP_LIMIT"] and not broker.sell_calls


def test_counters_reset_on_a_new_day(tmp_path):
    broker = FakeBroker([pos("000001")], {"000001": 90})
    bot, clock = make_bot(tmp_path, broker, max_orders_per_day=1)
    bot.step()
    assert bot.store.day["orders"] == 1
    broker._positions = [pos("000002")]
    broker.prices["000002"] = 90
    clock.advance(24 * 3600)                          # 다음 날 같은 시각
    clock.advance(60)
    bot.step()
    assert bot.store.day["orders"] == 1 and len(broker.sell_calls) == 2


def test_never_sells_more_than_tradable_quantity(tmp_path):
    broker = FakeBroker([pos(qty=10, tradable=4)], {"005930": 90})
    bot, _ = make_bot(tmp_path, broker)
    bot.step()
    assert broker.sell_calls == [("005930", 4)]


def test_zero_tradable_quantity_never_orders(tmp_path):
    broker = FakeBroker([pos(qty=10, tradable=0)], {"005930": 90})
    bot, _ = make_bot(tmp_path, broker)
    assert types(bot.step()) == ["SKIP_NO_QTY"] and not broker.sell_calls


def test_only_and_exclude_codes(tmp_path):
    broker = FakeBroker([pos("000001"), pos("000002"), pos("000003")], {c: 90 for c in ("000001", "000002", "000003")})
    bot, _ = make_bot(tmp_path, broker, only_codes=("000001", "000002"), exclude_codes=("000002",))
    bot.step()
    assert broker.sell_calls == [("000001", 10)]


# ---- 시세 검증 ------------------------------------------------------------------------------

def test_zero_price_and_out_of_limit_price_are_ignored(tmp_path):
    broker = FakeBroker([pos()], {"005930": Quote("005930", 0.0)})
    bot, clock = make_bot(tmp_path, broker)
    assert types(bot.step()) == ["SKIP_PRICE"]
    broker.prices["005930"] = Quote("005930", 50.0, upper=130.0, lower=70.0)  # 하한가 밖(오류 시세)
    clock.advance(20)
    assert types(bot.step()) == ["SKIP_PRICE"] and not broker.sell_calls


def test_sudden_jump_needs_two_consistent_readings(tmp_path):
    broker = FakeBroker([pos()], {"005930": 100})
    bot, clock = make_bot(tmp_path, broker)
    bot.step()
    broker.prices["005930"] = 60                      # 한 번에 -40%: 오류일 수 있어 믿지 않는다
    clock.advance(20)
    assert types(bot.step()) == ["SKIP_JUMP"] and not broker.sell_calls
    clock.advance(20)                                  # 다음 조회에서도 같은 가격이면 진짜 급락으로 본다
    assert types(bot.step()) == ["ORDER_SENT"]


def test_one_off_bad_tick_is_discarded(tmp_path):
    broker = FakeBroker([pos()], {"005930": 100})
    bot, clock = make_bot(tmp_path, broker)
    bot.step()
    broker.prices["005930"] = 40                       # 튀는 값
    clock.advance(20)
    assert types(bot.step()) == ["SKIP_JUMP"]
    broker.prices["005930"] = 100                      # 정상으로 돌아옴
    clock.advance(20)
    assert bot.step() == [] and not broker.sell_calls


# ---- 오류 처리 ------------------------------------------------------------------------------

def test_consecutive_errors_halt_the_bot_and_write_kill_switch(tmp_path):
    broker = FakeBroker([pos()], {"005930": 90})
    broker.quote_error = BrokerError("서버 오류")
    bot, clock = make_bot(tmp_path, broker, max_consecutive_errors=3)
    for _ in range(3):
        bot.step()
        clock.advance(20)
    assert bot.halted and (tmp_path / "STOP").exists()
    assert "HALTED" in types(bot.store.events) and broker.sell_calls == []
    assert bot.step() == []                            # 정지 뒤에는 아무것도 하지 않는다


def test_success_resets_the_error_counter(tmp_path):
    broker = FakeBroker([pos()], {"005930": 99})
    bot, clock = make_bot(tmp_path, broker, max_consecutive_errors=3)
    for i in range(10):                                # 오류-성공이 번갈아 나면 정지되지 않는다
        broker.quote_error = BrokerError("일시 오류") if i % 2 == 0 else None
        bot.step()
        clock.advance(20)
    assert not bot.halted


def test_closed_position_is_cleaned_from_state(tmp_path):
    broker = FakeBroker([pos()], {"005930": 99})
    bot, clock = make_bot(tmp_path, broker)
    bot.step()
    assert "005930" in bot.store.positions
    broker._positions = []                             # 사용자가 직접 매도해서 잔고에서 사라짐
    clock.advance(61)
    assert types(bot.step()) == ["POSITION_CLOSED"] and "005930" not in bot.store.positions


def test_log_file_records_events_as_json_lines(tmp_path):
    log = tmp_path / "log.jsonl"
    broker = FakeBroker([pos()], {"005930": 90})
    bot, _ = make_bot(tmp_path, broker, log_path=log, send_orders=False)
    bot.step()
    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["type"] == "ORDER_DRYRUN" and lines[0]["code"] == "005930"


def test_corrupt_state_file_starts_fresh_and_says_so(tmp_path):
    state = tmp_path / "state.json"
    state.write_text("{깨진 파일", encoding="utf-8")
    store = BotStore(state, None)
    assert store.positions == {} and store.events[0]["type"] == "STATE_RESET"
