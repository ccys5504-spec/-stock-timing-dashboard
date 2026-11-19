"""매도 봇 실행기.

  python -m trading.run --once          한 번만 점검하고 결과 표를 보여준다(주문은 설정대로 — 기본은 연습)
  python -m trading.run --check         증권사 연결 점검: 토큰·보유종목·시세만 읽는다(주문 없음)
  python -m trading.run                 장중에 계속 점검한다(장 마감 후 스스로 종료)
  python -m trading.run --ignore-hours  장 시간이 아니어도 점검한다(연습·시험용)

즉시 멈추려면 data/STOP_TRADING 파일을 만들거나 이 창에서 Ctrl+C를 누른다.
"""
from __future__ import annotations

import argparse
import sys
import time

from trading.broker import AppBroker, Broker, BrokerError, KiwoomBroker
from trading.config import ConfigError, BotConfig, load_config
from trading.engine import SellBot, now_kst
from trading.store import BotStore

LOUD = {"ORDER_SENT", "ORDER_DRYRUN", "ORDER_FAILED", "HALTED", "STOPPED", "SKIP_LIMIT", "SKIP_OPEN_ORDER", "ERROR"}


def build_broker(cfg: BotConfig) -> Broker:
    if cfg.broker == "app":
        return AppBroker()
    assert cfg.credentials is not None and cfg.base_url is not None
    return KiwoomBroker(cfg.base_url, cfg.credentials.appkey, cfg.credentials.secretkey)


def mode_banner(cfg: BotConfig) -> str:
    if cfg.broker == "app":
        return "연습 모드 — 증권사에 연결하지 않고 앱의 보유종목과 지연 시세를 씁니다. 주문은 보내지 않습니다."
    where = "모의투자" if cfg.broker == "kiwoom_mock" else "실전 계좌"
    if not cfg.send_orders:
        return f"읽기 전용({where}) — 계좌와 시세는 실제로 읽지만 주문은 보내지 않고 기록만 합니다."
    return f"⚠️ 주문 전송 켜짐({where}) — 규칙에 닿으면 실제로 시장가 매도 주문을 냅니다."


def print_event(event: dict) -> None:
    if event["type"] not in LOUD:
        return
    pieces = [f"[{event['ts'][11:19]}] {event['type']}"]
    for key in ("name", "code", "rule", "price", "qty", "reason", "error", "note", "message"):
        if event.get(key) not in (None, ""):
            value = event[key]
            pieces.append(f"{key}={value:,.0f}" if key == "price" else f"{key}={value}")
    print(" ".join(pieces), flush=True)


def print_table(bot: SellBot) -> None:
    if not bot.snapshot:
        print("(점검한 종목이 없습니다 — 장 시간이 아니거나 보유종목이 없습니다. 연습이면 --ignore-hours를 붙여보세요.)")
        return
    print(f"{'종목':<14}{'수량':>6}{'매입가':>11}{'현재가':>11}{'수익률':>8}{'고점':>8}{'매도선':>16}  상태")
    for s in bot.snapshot.values():
        status = "🚨 규칙 도달" if s["triggered"] else "유지"
        print(f"{s['name'][:12]:<14}{s['qty']:>6}{s['entry']:>11,.0f}{s['price']:>11,.0f}{s['ret']:>+8.1%}"
              f"{s['peak_ret']:>+8.1%}{s['floor_price']:>11,.0f}({s['floor']:+.0%})  {status}")


def run_check(cfg: BotConfig) -> int:
    broker = build_broker(cfg)
    try:
        positions = broker.positions()
        print(f"보유종목 {len(positions)}개를 읽었습니다.")
        for p in positions:
            q = broker.quote(p.code)
            print(f"  {p.name or p.code}({p.code}) {p.qty}주(매매가능 {p.tradable_qty}) 매입가 {p.avg_price:,.0f} 현재가 {q.price:,.0f}"
                  f" 미체결 매도 {broker.open_sell_qty(p.code)}주")
    except BrokerError as e:
        print(f"점검 실패: {e}")
        return 1
    print("점검 완료. 주문은 보내지 않았습니다.")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="매도 전용 자동매매 봇")
    parser.add_argument("--config", help="설정 파일 경로(기본: trading_config.toml)")
    parser.add_argument("--once", action="store_true", help="한 번만 점검하고 끝냅니다")
    parser.add_argument("--check", action="store_true", help="증권사 연결만 점검합니다(주문 없음)")
    parser.add_argument("--ignore-hours", action="store_true", help="장 시간이 아니어도 점검합니다(연습용)")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"설정 오류: {e}")
        return 2
    if args.ignore_hours:
        from dataclasses import replace
        cfg = replace(cfg, ignore_market_hours=True)

    print(mode_banner(cfg))
    if args.check:
        return run_check(cfg)

    bot = SellBot(cfg, build_broker(cfg), BotStore(cfg.state_path, cfg.log_path), notify=print_event)
    print(f"규칙: 손절 -{cfg.rule.stop_loss:.0%}, 이익 보호선 {', '.join(f'+{m:.0%}' for m in cfg.rule.milestones)}"
          f" / {cfg.poll_seconds}초마다 점검 / 정지: data/STOP_TRADING 파일 만들기 또는 Ctrl+C")
    try:
        while True:
            bot.step()
            if args.once:
                print_table(bot)
                return 0
            if bot.halted:
                return 3
            now = now_kst()
            if not cfg.ignore_market_hours and now.weekday() < 5 and now.time() > cfg.market_close:
                print("장 마감 시각이 지나 종료합니다.")
                return 0
            time.sleep(cfg.poll_seconds)
    except KeyboardInterrupt:
        print("\n사용자가 종료했습니다.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
