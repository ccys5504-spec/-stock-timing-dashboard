"""봇 설정 읽기와 검증.

설정 파일(trading_config.toml)은 사용자가 직접 만들고 git에 올리지 않는다(.gitignore). 앱키/시크릿키는 이 파일에만 두고,
로그·화면·오류 메시지에는 절대 찍지 않는다. 잘못된 설정(오타, 위험한 조합)은 시작 단계에서 막는다.
"""
from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from strategy.exit_rules import ExitRule

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "trading_config.toml"

BROKERS = ("app", "kiwoom_mock", "kiwoom_real")
BASE_URLS = {"kiwoom_mock": "https://mockapi.kiwoom.com", "kiwoom_real": "https://api.kiwoom.com"}

# 실전 계좌로 실제 주문을 내려면 설정 파일에 이 문장을 그대로 적어야 한다(실수로 켜는 것을 막는 확인 장치).
REAL_ORDERS_CONFIRMATION = "실전 계좌에서 실제 매도 주문이 나가는 것을 이해했습니다"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Credentials:
    appkey: str
    secretkey: str

    def __repr__(self) -> str:  # 로그나 예외에 실수로 찍혀도 값이 새지 않게
        return "Credentials(appkey=***, secretkey=***)"


@dataclass(frozen=True)
class BotConfig:
    broker: str = "app"                      # app(연습: 앱 보유종목+지연 시세) / kiwoom_mock(모의투자) / kiwoom_real(실전)
    send_orders: bool = False                # False면 주문을 보내지 않고 기록만 한다(기본)
    real_orders_confirmation: str = ""
    rule: ExitRule = field(default_factory=ExitRule)
    poll_seconds: int = 20
    positions_refresh_seconds: int = 60
    only_codes: tuple[str, ...] = ()         # 비우면 계좌의 모든 주식 보유종목이 대상
    exclude_codes: tuple[str, ...] = ()
    market_open: dt.time = dt.time(9, 0, 30)
    market_close: dt.time = dt.time(15, 19, 0)   # 15:20부터는 종가 단일가 구간이라 그 전에 멈춘다
    ignore_market_hours: bool = False        # 연습/점검용
    cooldown_seconds: int = 600              # 같은 종목에 주문을 낸 뒤 이 시간 동안은 다시 내지 않는다
    max_orders_per_day: int = 10
    max_sell_value_per_day: int = 0          # 원. 0이면 제한 없음(손절이 한도에 막히지 않게 기본은 끔)
    max_consecutive_errors: int = 5
    jump_confirm_ratio: float = 0.20         # 한 번에 이 비율 넘게 튄 시세는 다음 조회에서 확인될 때까지 믿지 않는다
    kill_switch_path: Path = ROOT / "data" / "STOP_TRADING"
    state_path: Path = ROOT / "data" / "trading_state.json"
    log_path: Path = ROOT / "data" / "trading_log.jsonl"
    credentials: Credentials | None = None

    @property
    def base_url(self) -> str | None:
        return BASE_URLS.get(self.broker)


_ALLOWED_TOP = {
    "broker", "send_orders", "real_orders_confirmation", "poll_seconds", "positions_refresh_seconds", "only_codes",
    "exclude_codes", "market_open", "market_close", "ignore_market_hours", "cooldown_seconds", "max_orders_per_day",
    "max_sell_value_per_day", "max_consecutive_errors", "jump_confirm_ratio", "kill_switch_path", "state_path",
    "log_path", "rule", "kiwoom_mock", "kiwoom_real",
}


def _time(value: str, name: str) -> dt.time:
    try:
        return dt.datetime.strptime(value, "%H:%M:%S").time()
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{name}은(는) 'HH:MM:SS' 형식이어야 합니다: {value!r}") from e


def _codes(values, name: str) -> tuple[str, ...]:
    out = []
    for v in values or []:
        code = str(v).strip().zfill(6)
        if len(code) != 6 or not code.isdigit():
            raise ConfigError(f"{name}의 종목코드는 숫자 6자리여야 합니다: {v!r}")
        out.append(code)
    return tuple(out)


def _path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def parse_config(raw: dict) -> BotConfig:
    unknown = set(raw) - _ALLOWED_TOP
    if unknown:
        raise ConfigError(f"알 수 없는 설정 항목(오타 확인): {', '.join(sorted(unknown))}")

    broker = raw.get("broker", "app")
    if broker not in BROKERS:
        raise ConfigError(f"broker는 {BROKERS} 중 하나여야 합니다: {broker!r}")
    send_orders = bool(raw.get("send_orders", False))
    confirmation = str(raw.get("real_orders_confirmation", ""))

    rule_raw = raw.get("rule", {})
    bad_rule = set(rule_raw) - {"stop_loss", "milestones"}
    if bad_rule:
        raise ConfigError(f"[rule]에 알 수 없는 항목: {', '.join(sorted(bad_rule))}")
    stop_loss = float(rule_raw.get("stop_loss", 0.03))
    milestones = tuple(sorted(float(m) for m in rule_raw.get("milestones", (0.05, 0.10, 0.20))))
    if not 0 < stop_loss < 0.5:
        raise ConfigError("stop_loss는 0보다 크고 0.5(50%)보다 작아야 합니다. 예: 0.03 = -3%")
    if any(m <= 0 for m in milestones):
        raise ConfigError("milestones는 모두 0보다 커야 합니다. 예: [0.05, 0.10, 0.20]")

    cfg = dict(
        broker=broker, send_orders=send_orders, real_orders_confirmation=confirmation,
        rule=ExitRule(stop_loss=stop_loss, milestones=milestones),
        poll_seconds=int(raw.get("poll_seconds", 20)),
        positions_refresh_seconds=int(raw.get("positions_refresh_seconds", 60)),
        only_codes=_codes(raw.get("only_codes"), "only_codes"),
        exclude_codes=_codes(raw.get("exclude_codes"), "exclude_codes"),
        market_open=_time(raw.get("market_open", "09:00:30"), "market_open"),
        market_close=_time(raw.get("market_close", "15:19:00"), "market_close"),
        ignore_market_hours=bool(raw.get("ignore_market_hours", False)),
        cooldown_seconds=int(raw.get("cooldown_seconds", 600)),
        max_orders_per_day=int(raw.get("max_orders_per_day", 10)),
        max_sell_value_per_day=int(raw.get("max_sell_value_per_day", 0)),
        max_consecutive_errors=int(raw.get("max_consecutive_errors", 5)),
        jump_confirm_ratio=float(raw.get("jump_confirm_ratio", 0.20)),
        kill_switch_path=_path(raw.get("kill_switch_path"), ROOT / "data" / "STOP_TRADING"),
        state_path=_path(raw.get("state_path"), ROOT / "data" / "trading_state.json"),
        log_path=_path(raw.get("log_path"), ROOT / "data" / "trading_log.jsonl"),
    )
    if cfg["poll_seconds"] < 5:
        raise ConfigError("poll_seconds는 5초 이상이어야 합니다(증권사 호출 한도: 초당 5회).")
    if cfg["market_open"] >= cfg["market_close"]:
        raise ConfigError("market_open이 market_close보다 늦습니다.")
    if cfg["only_codes"] and set(cfg["only_codes"]) & set(cfg["exclude_codes"]):
        raise ConfigError("only_codes와 exclude_codes에 같은 종목이 있습니다.")

    if broker == "app" and send_orders:
        raise ConfigError("broker = 'app'(연습)에서는 주문을 보낼 수 없습니다. send_orders = false로 두세요.")
    if broker == "kiwoom_real" and send_orders and confirmation != REAL_ORDERS_CONFIRMATION:
        raise ConfigError(
            "실전 계좌로 실제 주문을 내려면 real_orders_confirmation에 다음 문장을 그대로 적어야 합니다:\n"
            f"  {REAL_ORDERS_CONFIRMATION}"
        )

    credentials = None
    if broker in BASE_URLS:
        section = raw.get(broker, {})
        appkey, secretkey = str(section.get("appkey", "")).strip(), str(section.get("secretkey", "")).strip()
        if not appkey or not secretkey or appkey.startswith("여기에") or secretkey.startswith("여기에"):
            raise ConfigError(
                f"[{broker}] 항목에 appkey와 secretkey를 직접 적어주세요(모의투자 키와 실전 키는 서로 다릅니다). "
                "이 키는 이 컴퓨터의 trading_config.toml에만 두고 다른 곳에 올리지 마세요."
            )
        credentials = Credentials(appkey, secretkey)
    return BotConfig(credentials=credentials, **cfg)


def load_config(path: Path | str | None = None) -> BotConfig:
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if not p.exists():
        raise ConfigError(
            f"설정 파일이 없습니다: {p}\ntrading_config.example.toml을 trading_config.toml로 복사한 뒤 내용을 채워주세요."
        )
    try:
        with open(p, "rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"설정 파일을 읽을 수 없습니다({p.name}): {e}") from e
    return parse_config(raw)
