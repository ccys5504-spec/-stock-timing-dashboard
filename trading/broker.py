"""증권사 연결. 키움 REST API 명세(공식 저장소의 kiwoom_api_spec.json, 2026-11-19 확인)를 그대로 따른다.

사용하는 API는 아래 여섯 가지뿐이다:
  au10001 접근토큰 발급   POST /oauth2/token
  kt00018 계좌평가잔고내역  POST /api/dostk/acnt   (보유종목·매입가·매매가능수량)
  ka10001 주식기본정보     POST /api/dostk/stkinfo (현재가·상한가·하한가)
  kt10001 주식 매도주문    POST /api/dostk/ordr    (시장가 매도)
  ka10075 미체결요청       POST /api/dostk/acnt    (이미 낸 매도 주문이 남아 있는지)
  (kt10003 취소주문은 사람이 직접 하도록 일부러 호출하지 않는다)
⚠️ 매수 주문(kt10000)은 이 파일 어디에서도 호출하지 않는다 — 매수 메서드가 아예 없다.

⚠️ 이 코드는 공식 명세로 만들고 가짜 서버로 시험했지만, 실제 키움 서버(모의투자 포함)에 연결해 검증한 적은 없다.
반드시 모의투자 계좌와 `python -m trading.run --check`로 먼저 확인한 뒤 실전에 쓸 것.
"""
from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Protocol

import requests

KST = dt.timezone(dt.timedelta(hours=9))
TIMEOUT_SECONDS = 10
MAX_PAGES = 10


class BrokerError(RuntimeError):
    """증권사가 요청을 거부했거나 응답을 이해할 수 없을 때."""


@dataclass(frozen=True)
class Position:
    code: str
    name: str
    qty: int
    tradable_qty: int
    avg_price: float          # 1주당 매입가
    last_price: float | None  # 잔고 조회 시점의 현재가(참고용)


@dataclass(frozen=True)
class Quote:
    code: str
    price: float
    upper: float | None = None   # 상한가
    lower: float | None = None   # 하한가


@dataclass(frozen=True)
class OrderResult:
    order_no: str
    message: str = ""


class Broker(Protocol):
    """봇이 쓰는 기능의 전부. 매수 기능은 일부러 없다."""

    def positions(self) -> list[Position]: ...
    def quote(self, code: str) -> Quote: ...
    def open_sell_qty(self, code: str) -> int: ...
    def sell_market(self, code: str, qty: int) -> OrderResult: ...


def parse_number(value) -> int:
    """'000000059000', '+74100', '-00000000196888', '1,234' 같은 문자열을 정수로. 비어 있으면 0."""
    if value is None:
        return 0
    text = str(value).strip().replace(",", "")
    if not text:
        return 0
    try:
        return int(Decimal(text))
    except (InvalidOperation, ValueError) as e:
        raise BrokerError(f"숫자를 읽을 수 없습니다: {value!r}") from e


def parse_code(raw: str) -> str | None:
    """'A005930' -> '005930'. 주식(A)이 아니면(ELW=J, ETN=Q 등) None."""
    raw = (raw or "").strip()
    if len(raw) == 7 and raw[0] == "A" and raw[1:].isdigit():
        return raw[1:]
    if len(raw) == 6 and raw.isdigit():
        return raw
    return None


class KiwoomBroker:
    def __init__(self, base_url: str, appkey: str, secretkey: str, *, session: requests.Session | None = None,
                 clock=time.time, sleep=time.sleep, min_interval: float = 0.25):
        self._base = base_url.rstrip("/")
        self._appkey, self._secret = appkey, secretkey
        self._session = session or requests.Session()
        self._clock, self._sleep = clock, sleep
        self._min_interval = min_interval  # 증권사 한도(초당 5회)보다 넉넉하게 간격을 둔다
        self._last_call = 0.0
        self._token: str | None = None
        self._token_expires: float = 0.0

    # ---- 내부 ----
    def _throttle(self) -> None:
        wait = self._min_interval - (self._clock() - self._last_call)
        if wait > 0:
            self._sleep(wait)
        self._last_call = self._clock()

    def _ensure_token(self) -> str:
        if self._token and self._token_expires - self._clock() > 300:  # 만료 5분 전에 미리 새로 받는다
            return self._token
        self._throttle()
        r = self._session.post(
            f"{self._base}/oauth2/token",
            json={"grant_type": "client_credentials", "appkey": self._appkey, "secretkey": self._secret},
            headers={"Content-Type": "application/json;charset=UTF-8"}, timeout=TIMEOUT_SECONDS,
        )
        data = self._json(r, "au10001")
        token = data.get("token")
        if not token:
            raise BrokerError("접근토큰 응답에 token이 없습니다.")
        self._token = str(token)
        try:  # expires_dt 예: 20241107083713 (한국 시간)
            expires = dt.datetime.strptime(str(data["expires_dt"]), "%Y%m%d%H%M%S").replace(tzinfo=KST)
            self._token_expires = expires.timestamp()
        except (KeyError, ValueError):
            self._token_expires = self._clock() + 3600  # 만료 시각을 못 읽으면 1시간으로 보수적으로
        return self._token

    @staticmethod
    def _json(response: requests.Response, api_id: str) -> dict:
        try:
            response.raise_for_status()
            data = response.json()
        except requests.HTTPError as e:
            raise BrokerError(f"{api_id} HTTP 오류: {e.response.status_code}") from e
        except ValueError as e:
            raise BrokerError(f"{api_id} 응답이 JSON이 아닙니다.") from e
        if str(data.get("return_code", "0")) != "0":
            raise BrokerError(f"{api_id} 실패: return_code={data.get('return_code')} {str(data.get('return_msg', '')).strip()}")
        return data

    def _call(self, api_id: str, path: str, body: dict, cont_key: str | None = None) -> tuple[dict, requests.Response]:
        token = self._ensure_token()
        headers = {"Content-Type": "application/json;charset=UTF-8", "api-id": api_id, "authorization": f"Bearer {token}"}
        if cont_key:
            headers.update({"cont-yn": "Y", "next-key": cont_key})
        self._throttle()
        r = self._session.post(f"{self._base}{path}", json=body, headers=headers, timeout=TIMEOUT_SECONDS)
        return self._json(r, api_id), r

    # ---- 조회 ----
    def positions(self) -> list[Position]:
        rows: list[dict] = []
        cont_key = None
        for _ in range(MAX_PAGES):
            data, resp = self._call("kt00018", "/api/dostk/acnt", {"qry_tp": "1", "dmst_stex_tp": "KRX"}, cont_key)
            rows += data.get("acnt_evlt_remn_indv_tot") or []
            if resp.headers.get("cont-yn") != "Y":
                break
            cont_key = resp.headers.get("next-key")
            if not cont_key:
                break
        else:
            raise BrokerError("보유종목이 너무 많아 끝까지 읽지 못했습니다.")

        merged: dict[str, dict] = {}
        for row in rows:
            code = parse_code(row.get("stk_cd"))
            if code is None:
                continue  # 주식이 아닌 종목(ELW/ETN)은 다루지 않는다
            qty, tradable = parse_number(row.get("rmnd_qty")), parse_number(row.get("trde_able_qty"))
            if qty <= 0:
                continue
            cur = merged.setdefault(code, {"name": str(row.get("stk_nm", "")).strip(), "qty": 0, "tradable": 0,
                                           "cost": 0, "last": None})
            cur["qty"] += qty
            cur["tradable"] += tradable
            cur["cost"] += parse_number(row.get("pur_pric")) * qty  # 같은 종목이 여러 줄이면 수량 가중 평균
            price = abs(parse_number(row.get("cur_prc")))
            cur["last"] = price or cur["last"]
        return [Position(code, v["name"], v["qty"], v["tradable"], v["cost"] / v["qty"], v["last"])
                for code, v in merged.items()]

    def quote(self, code: str) -> Quote:
        data, _ = self._call("ka10001", "/api/dostk/stkinfo", {"stk_cd": code})
        price = abs(parse_number(data.get("cur_prc")))  # '+74100'/'-74100'의 부호는 전일 대비 방향이라 가격에서는 뗀다
        if price <= 0:
            raise BrokerError(f"{code} 현재가를 읽을 수 없습니다: {data.get('cur_prc')!r}")
        upper = abs(parse_number(data.get("upl_pric"))) or None
        lower = abs(parse_number(data.get("lst_pric"))) or None
        return Quote(code, float(price), float(upper) if upper else None, float(lower) if lower else None)

    def open_sell_qty(self, code: str) -> int:
        data, _ = self._call("ka10075", "/api/dostk/acnt",
                             {"all_stk_tp": "1", "trde_tp": "1", "stk_cd": code, "stex_tp": "0"})
        total = 0
        for row in data.get("oso") or []:
            if parse_code(row.get("stk_cd")) == code:
                total += parse_number(row.get("oso_qty"))
        return total

    # ---- 주문(매도만) ----
    def sell_market(self, code: str, qty: int) -> OrderResult:
        if qty <= 0 or int(qty) != qty:
            raise BrokerError(f"주문 수량이 올바르지 않습니다: {qty}")
        data, _ = self._call("kt10001", "/api/dostk/ordr", {
            "dmst_stex_tp": "KRX", "stk_cd": code, "ord_qty": str(int(qty)), "ord_uv": "", "trde_tp": "3", "cond_uv": "",
        })
        return OrderResult(str(data.get("ord_no", "")), str(data.get("return_msg", "")).strip())


class AppBroker:
    """연습용: 증권사에 연결하지 않고 이 앱의 보유종목 목록과 (지연된) 일봉 종가를 쓴다. 주문은 할 수 없다.

    키가 없어도 규칙과 로그를 미리 확인해 볼 수 있게 하려는 용도다. 시세가 실시간이 아니므로 결과는 참고용이다."""

    def __init__(self, holdings_loader=None, price_loader=None, name_resolver=None):
        self._holdings, self._price, self._name = holdings_loader, price_loader, name_resolver

    def _load(self):
        if self._holdings is None:  # 느린 import는 실제로 쓸 때만
            from data.fetch import fetch_ohlcv, load_holdings, resolve_stock_name
            self._holdings = load_holdings
            self._price = lambda code: float(fetch_ohlcv(code, years=1)["Close"].iloc[-1])
            self._name = resolve_stock_name

    def positions(self) -> list[Position]:
        self._load()
        out = []
        for h in self._holdings():
            code, qty, cost = parse_code(str(h.get("종목코드", "")).strip().zfill(6)), int(float(h.get("수량") or 0)), float(h.get("매입단가") or 0)
            if code and qty > 0 and cost > 0:
                out.append(Position(code, (self._name(code) if self._name else None) or code, qty, qty, cost, None))
        return out

    def quote(self, code: str) -> Quote:
        self._load()
        return Quote(code, self._price(code))

    def open_sell_qty(self, code: str) -> int:
        return 0

    def sell_market(self, code: str, qty: int) -> OrderResult:
        raise BrokerError("연습 모드(app)에서는 주문을 보낼 수 없습니다.")
