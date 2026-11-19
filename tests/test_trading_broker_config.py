"""키움 어댑터(가짜 HTTP)와 설정 검증, 그리고 '매수 기능이 없다'는 보장."""
import inspect
import re
from pathlib import Path

import pytest
import requests

from trading import broker as broker_module
from trading.broker import AppBroker, BrokerError, KiwoomBroker, parse_code, parse_number
from trading.config import (ConfigError, REAL_ORDERS_CONFIRMATION, load_config, parse_config)

ROOT = Path(__file__).resolve().parent.parent


class FakeResponse:
    def __init__(self, data, status=200, headers=None):
        self._data, self.status_code, self.headers = data, status, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.HTTPError(f"{self.status_code}")
            err.response = self
            raise err

    def json(self):
        if isinstance(self._data, Exception):
            raise self._data
        return self._data


class FakeSession:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers or {}})
        key = (headers or {}).get("api-id") or "token"
        handler = self.routes[key]
        item = handler.pop(0) if isinstance(handler, list) else handler
        return item(json) if callable(item) else item


TOKEN_OK = FakeResponse({"return_code": 0, "token": "TKN", "expires_dt": "20991231235959", "return_msg": "ok"})


def make_broker(routes, **kw):
    routes = {"token": TOKEN_OK, **routes}
    session = FakeSession(routes)
    b = KiwoomBroker("https://mockapi.kiwoom.com", "APPKEY", "SECRET", session=session,
                     sleep=lambda s: None, min_interval=0, **kw)
    return b, session


# ---- 숫자/코드 파싱 -------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [("000000059000", 59000), ("+74100", 74100), ("-00000000196888", -196888),
                                          ("1,234", 1234), ("", 0), (None, 0), (" 55 ", 55), ("12.0", 12)])
def test_parse_number(raw, expected):
    assert parse_number(raw) == expected


def test_parse_number_rejects_garbage():
    with pytest.raises(BrokerError):
        parse_number("abc")


@pytest.mark.parametrize("raw,expected", [("A005930", "005930"), ("005930", "005930"), ("J0001234", None),
                                          ("Q500001", None), ("", None), (None, None), ("A12", None)])
def test_parse_code(raw, expected):
    assert parse_code(raw) == expected


# ---- 토큰/조회 ------------------------------------------------------------------------------

def test_token_requested_once_and_reused():
    b, s = make_broker({"ka10001": lambda body: FakeResponse({"return_code": 0, "cur_prc": "+74100"})})
    b.quote("005930")
    b.quote("005930")
    token_calls = [c for c in s.calls if c["url"].endswith("/oauth2/token")]
    assert len(token_calls) == 1
    assert token_calls[0]["json"] == {"grant_type": "client_credentials", "appkey": "APPKEY", "secretkey": "SECRET"}
    assert s.calls[1]["headers"]["authorization"] == "Bearer TKN"


def test_expired_token_is_renewed():
    now = {"t": 2_000_000_000.0}  # 2033년. 아래 토큰의 만료(2000년)는 이미 지난 시각
    short = FakeResponse({"return_code": 0, "token": "T1", "expires_dt": "20000101000000"})
    b, s = make_broker({"token": [short, TOKEN_OK],
                        "ka10001": lambda body: FakeResponse({"return_code": 0, "cur_prc": "100"})},
                       clock=lambda: now["t"])
    b.quote("005930")
    b.quote("005930")
    assert len([c for c in s.calls if c["url"].endswith("/oauth2/token")]) == 2


def test_quote_strips_sign_and_reads_limits():
    b, _ = make_broker({"ka10001": FakeResponse({"return_code": 0, "cur_prc": "-74100", "upl_pric": "+96300", "lst_pric": "-51900"})})
    q = b.quote("005930")
    assert (q.price, q.upper, q.lower) == (74100.0, 96300.0, 51900.0)


def test_quote_with_zero_price_is_an_error():
    b, _ = make_broker({"ka10001": FakeResponse({"return_code": 0, "cur_prc": "0"})})
    with pytest.raises(BrokerError):
        b.quote("005930")


def test_api_failure_return_code_becomes_error_without_leaking_keys():
    b, _ = make_broker({"ka10001": FakeResponse({"return_code": 5, "return_msg": "허용되지 않은 IP입니다"})})
    with pytest.raises(BrokerError) as e:
        b.quote("005930")
    assert "허용되지 않은 IP" in str(e.value) and "APPKEY" not in str(e.value) and "SECRET" not in str(e.value)


def test_http_error_and_non_json_become_broker_error():
    b, _ = make_broker({"ka10001": [FakeResponse({}, status=500), FakeResponse(ValueError("x"))]})
    with pytest.raises(BrokerError):
        b.quote("005930")
    with pytest.raises(BrokerError):
        b.quote("005930")


def test_token_failure_is_error():
    b, _ = make_broker({"token": FakeResponse({"return_code": 0})})
    with pytest.raises(BrokerError):
        b.quote("005930")


def test_positions_parse_filters_non_stocks_and_merges_duplicates():
    rows = [
        {"stk_cd": "A005930", "stk_nm": "삼성전자", "rmnd_qty": "000000000010", "trde_able_qty": "000000000010",
         "pur_pric": "000000070000", "cur_prc": "+000000074100"},
        {"stk_cd": "A005930", "stk_nm": "삼성전자", "rmnd_qty": "000000000030", "trde_able_qty": "000000000020",
         "pur_pric": "000000074000", "cur_prc": "+000000074100"},
        {"stk_cd": "J0012345", "stk_nm": "ELW", "rmnd_qty": "5", "trde_able_qty": "5", "pur_pric": "100", "cur_prc": "100"},
        {"stk_cd": "A000660", "stk_nm": "SK하이닉스", "rmnd_qty": "0", "trde_able_qty": "0", "pur_pric": "1", "cur_prc": "1"},
    ]
    b, s = make_broker({"kt00018": FakeResponse({"return_code": 0, "acnt_evlt_remn_indv_tot": rows})})
    result = b.positions()
    assert len(result) == 1
    p = result[0]
    assert (p.code, p.name, p.qty, p.tradable_qty) == ("005930", "삼성전자", 40, 30)
    assert p.avg_price == pytest.approx((70000 * 10 + 74000 * 30) / 40)
    assert s.calls[-1]["json"] == {"qry_tp": "1", "dmst_stex_tp": "KRX"}


def test_positions_follow_continuation_pages():
    page = lambda code, cont: FakeResponse(
        {"return_code": 0, "acnt_evlt_remn_indv_tot": [{"stk_cd": f"A{code}", "stk_nm": code, "rmnd_qty": "1",
                                                        "trde_able_qty": "1", "pur_pric": "100", "cur_prc": "100"}]},
        headers={"cont-yn": "Y", "next-key": "K1"} if cont else {})
    b, s = make_broker({"kt00018": [page("000001", True), page("000002", False)]})
    assert {p.code for p in b.positions()} == {"000001", "000002"}
    assert s.calls[-1]["headers"].get("next-key") == "K1" and s.calls[-1]["headers"].get("cont-yn") == "Y"


def test_open_sell_qty_sums_only_that_stock():
    oso = [{"stk_cd": "A005930", "oso_qty": "000000000004"}, {"stk_cd": "A005930", "oso_qty": "3"},
           {"stk_cd": "A000660", "oso_qty": "9"}]
    b, s = make_broker({"ka10075": FakeResponse({"return_code": 0, "oso": oso})})
    assert b.open_sell_qty("005930") == 7
    assert s.calls[-1]["json"]["trde_tp"] == "1"  # 매도만 조회


# ---- 주문 ----------------------------------------------------------------------------------

def test_sell_market_sends_exact_spec_body():
    b, s = make_broker({"kt10001": FakeResponse({"return_code": 0, "return_msg": "매도주문이 완료되었습니다.", "ord_no": "0000139"})})
    result = b.sell_market("005930", 7)
    call = s.calls[-1]
    assert call["url"] == "https://mockapi.kiwoom.com/api/dostk/ordr" and call["headers"]["api-id"] == "kt10001"
    assert call["json"] == {"dmst_stex_tp": "KRX", "stk_cd": "005930", "ord_qty": "7", "ord_uv": "", "trde_tp": "3", "cond_uv": ""}
    assert result.order_no == "0000139"


@pytest.mark.parametrize("qty", [0, -3, 2.5])
def test_sell_market_rejects_bad_quantity_before_any_call(qty):
    b, s = make_broker({})
    with pytest.raises(BrokerError):
        b.sell_market("005930", qty)
    assert s.calls == []


def test_rejected_order_raises():
    b, _ = make_broker({"kt10001": FakeResponse({"return_code": 20, "return_msg": "장이 열리지 않았습니다"})})
    with pytest.raises(BrokerError):
        b.sell_market("005930", 1)


def test_broker_throttles_calls():
    now, slept = {"t": 100.0}, []
    session = FakeSession({"token": TOKEN_OK, "ka10001": FakeResponse({"return_code": 0, "cur_prc": "100"})})
    b = KiwoomBroker("https://mockapi.kiwoom.com", "A", "S", session=session, clock=lambda: now["t"],
                     sleep=lambda s: slept.append(s), min_interval=0.25)
    b.quote("005930")
    assert slept and max(slept) <= 0.25


# ---- 매수 기능이 없다는 보장 ----------------------------------------------------------------

def test_broker_has_no_buy_capability():
    for cls in (KiwoomBroker, AppBroker):
        names = [n.lower() for n in dir(cls) if not n.startswith("__")]
        assert not any("buy" in n for n in names), cls
    src = inspect.getsource(broker_module)
    assert "kt10000" not in src.replace("kt10000)은", "")  # 설명 주석 한 군데 외에는 코드에 쓰지 않는다
    assert not re.search(r'api[-_]?id["\']?\s*[:=]\s*["\']kt10000', src)


def test_no_trading_module_calls_buy_api():
    for path in (ROOT / "trading").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        calls = re.findall(r'_call\(\s*["\'](kt\d+|ka\d+|au\d+)["\']', text)
        assert "kt10000" not in calls, path


def test_app_broker_cannot_order():
    b = AppBroker(holdings_loader=lambda: [], price_loader=lambda c: 1.0)
    with pytest.raises(BrokerError):
        b.sell_market("005930", 1)


def test_app_broker_reads_holdings_with_injected_loaders():
    b = AppBroker(holdings_loader=lambda: [{"종목코드": "5930", "수량": 10, "매입단가": 70000, "매수일": "2026-01-02"},
                                           {"종목코드": "000660", "수량": 0, "매입단가": 1}],
                  price_loader=lambda c: 71000.0, name_resolver=lambda c: "삼성전자")
    [p] = b.positions()
    assert (p.code, p.qty, p.avg_price, p.name) == ("005930", 10, 70000.0, "삼성전자")
    assert b.quote("005930").price == 71000.0


# ---- 설정 ----------------------------------------------------------------------------------

def test_defaults_are_safe():
    cfg = parse_config({})
    assert cfg.broker == "app" and cfg.send_orders is False and cfg.credentials is None
    assert cfg.rule.stop_loss == 0.03 and cfg.rule.milestones == (0.05, 0.10, 0.20)


def test_example_config_parses_in_practice_mode():
    cfg = load_config(ROOT / "trading_config.example.toml")
    assert cfg.broker == "app" and not cfg.send_orders


def test_missing_config_file_gives_helpful_error(tmp_path):
    with pytest.raises(ConfigError, match="trading_config.example.toml"):
        load_config(tmp_path / "nope.toml")


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="send_order"):
        parse_config({"send_order": True})
    with pytest.raises(ConfigError):
        parse_config({"rule": {"stop": 0.03}})


def test_app_mode_cannot_send_orders():
    with pytest.raises(ConfigError):
        parse_config({"broker": "app", "send_orders": True})


def test_kiwoom_requires_real_keys_not_placeholders():
    with pytest.raises(ConfigError):
        parse_config({"broker": "kiwoom_mock"})
    with pytest.raises(ConfigError):
        parse_config({"broker": "kiwoom_mock", "kiwoom_mock": {"appkey": "여기에 모의투자 앱키", "secretkey": "여기에 모의투자 시크릿키"}})
    cfg = parse_config({"broker": "kiwoom_mock", "kiwoom_mock": {"appkey": "a", "secretkey": "b"}})
    assert cfg.base_url == "https://mockapi.kiwoom.com" and cfg.send_orders is False


def test_real_orders_need_exact_confirmation_sentence():
    base = {"broker": "kiwoom_real", "send_orders": True, "kiwoom_real": {"appkey": "a", "secretkey": "b"}}
    with pytest.raises(ConfigError):
        parse_config(base)
    with pytest.raises(ConfigError):
        parse_config({**base, "real_orders_confirmation": REAL_ORDERS_CONFIRMATION + "."})
    cfg = parse_config({**base, "real_orders_confirmation": REAL_ORDERS_CONFIRMATION})
    assert cfg.base_url == "https://api.kiwoom.com" and cfg.send_orders
    # 읽기 전용 실전 연결은 확인 문장이 필요 없다
    assert not parse_config({**base, "send_orders": False}).send_orders


def test_mock_orders_do_not_need_confirmation():
    cfg = parse_config({"broker": "kiwoom_mock", "send_orders": True, "kiwoom_mock": {"appkey": "a", "secretkey": "b"}})
    assert cfg.send_orders


def test_credentials_never_appear_in_repr_or_str():
    cfg = parse_config({"broker": "kiwoom_mock", "kiwoom_mock": {"appkey": "SUPERSECRETKEY", "secretkey": "OTHERSECRET"}})
    for text in (repr(cfg), str(cfg), repr(cfg.credentials)):
        assert "SUPERSECRETKEY" not in text and "OTHERSECRET" not in text


@pytest.mark.parametrize("raw", [
    {"rule": {"stop_loss": 0}}, {"rule": {"stop_loss": 0.6}}, {"rule": {"milestones": [0.05, -0.1]}},
    {"poll_seconds": 1}, {"market_open": "16:00:00"}, {"market_open": "9시"}, {"only_codes": ["abc"]}, {"only_codes": ["1234567"]},
    {"only_codes": ["005930"], "exclude_codes": ["005930"]}, {"broker": "kiwoom"},
])
def test_invalid_values_rejected(raw):
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_codes_are_zero_padded_and_milestones_sorted():
    cfg = parse_config({"only_codes": [5930, "660"], "rule": {"milestones": [0.2, 0.05, 0.1]}})
    assert cfg.only_codes == ("005930", "000660") and cfg.rule.milestones == (0.05, 0.1, 0.2)


def test_broken_toml_is_reported(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("broker = ", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)
