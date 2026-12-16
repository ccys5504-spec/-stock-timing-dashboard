"""브리핑 발송: 설정·메일 구성·휴장일·공개 로그 안전성. 실제 SMTP/네트워크는 쓰지 않는다."""
import datetime as dt
import sys
import types

import pytest

from briefing import run as R
from briefing import send as S
from data import fetch as F
from data.market_info import KST
from tests.test_briefing import WED, run_collect

SECRET_PW = "abcd efgh ijkl mnop"
ENV = {"BRIEFING_SMTP_USER": "me@example.com", "BRIEFING_SMTP_PASSWORD": SECRET_PW, "BRIEFING_TO": "to@example.com"}


class FakeSMTP:
    instances = []

    def __init__(self):
        self.logged_in, self.sent = None, []
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def login(self, user, password):
        self.logged_in = (user, password)

    def send_message(self, msg):
        self.sent.append(msg)


# ---- 설정/메일 구성 ------------------------------------------------------------------------

def test_config_requires_user_and_password_and_names_only_the_missing_variables():
    with pytest.raises(S.SendConfigError) as e:
        S.config_from_env({"BRIEFING_SMTP_USER": "me@example.com"})
    assert "BRIEFING_SMTP_PASSWORD" in str(e.value) and "me@example.com" not in str(e.value)
    with pytest.raises(S.SendConfigError):
        S.config_from_env({})


def test_config_strips_spaces_from_app_password_and_defaults_recipient_to_sender():
    cfg = S.config_from_env({"BRIEFING_SMTP_USER": " me@example.com ", "BRIEFING_SMTP_PASSWORD": SECRET_PW})
    assert cfg.password == "abcdefghijklmnop" and cfg.recipient == "me@example.com"
    assert S.config_from_env(ENV).recipient == "to@example.com"


def test_password_never_in_repr():
    cfg = S.config_from_env(ENV)
    assert "abcd" not in repr(cfg) and "abcd" not in str(cfg)


def test_subject_and_message_parts():
    data = run_collect()
    subject = S.build_subject(data)
    assert subject.startswith("[일일 브리핑] 12/16(수)") and data["mood"]["label"] in subject
    msg = S.build_message(S.config_from_env(ENV), subject, "텍스트 본문", "<p>HTML 본문</p>")
    assert msg["To"] == "to@example.com" and msg["From"] == "me@example.com"
    assert msg.get_body(("plain",)).get_content().strip() == "텍스트 본문"
    assert "HTML 본문" in msg.get_body(("html",)).get_content()
    stale = run_collect(fetch=lambda *a: __import__("tests.test_briefing", fromlist=["x"]).make_fetch(default_date=dt.date(2026, 12, 14))(*a))
    assert "산출 불가" in S.build_subject(stale)


def test_send_email_logs_in_then_sends_once():
    FakeSMTP.instances.clear()
    cfg = S.config_from_env(ENV)
    S.send_email(cfg, "제목", "본문", "<b>본문</b>", smtp_factory=FakeSMTP)
    smtp = FakeSMTP.instances[0]
    assert smtp.logged_in == ("me@example.com", "abcdefghijklmnop") and len(smtp.sent) == 1


# ---- 휴장일 --------------------------------------------------------------------------------

def test_weekend_and_fixed_closed_days(monkeypatch):
    monkeypatch.setitem(sys.modules, "holidays", None)  # 라이브러리 없이도 주말·고정 휴장은 판단한다
    assert S.market_closed_reason(dt.date(2026, 12, 19)) == "주말"
    assert "연말" in S.market_closed_reason(dt.date(2026, 12, 31))
    assert "근로자" in S.market_closed_reason(dt.date(2026, 5, 1))
    assert S.market_closed_reason(dt.date(2026, 12, 16)) is None  # 라이브러리 없으면 평일은 그대로 보낸다


def test_public_holiday_from_library(monkeypatch):
    fake = types.SimpleNamespace(KR=lambda years: {dt.date(2026, 12, 25): "크리스마스"})
    monkeypatch.setitem(sys.modules, "holidays", fake)
    assert S.market_closed_reason(dt.date(2026, 12, 25)) == "공휴일(크리스마스)"
    assert S.market_closed_reason(dt.date(2026, 12, 24)) is None


# ---- 실행기: 공개 로그 안전 ----------------------------------------------------------------

def test_closed_day_skips_without_sending(capsys):
    sent = []
    code = R.run_send(False, now=dt.datetime(2026, 12, 19, 8, 10, tzinfo=KST), env=ENV,
                      collect_fn=lambda now: run_collect(now=now), sender=lambda *a: sent.append(a))
    assert code == 0 and sent == [] and "주말" in capsys.readouterr().out


def test_force_sends_even_on_closed_day():
    sent = []
    code = R.run_send(True, now=dt.datetime(2026, 12, 19, 8, 10, tzinfo=KST), env=ENV,
                      collect_fn=lambda now: run_collect(now=now), sender=lambda *a: sent.append(a))
    assert code == 0 and len(sent) == 1


def test_missing_settings_returns_2_without_collecting(capsys):
    called = []
    code = R.run_send(False, now=WED, env={}, collect_fn=lambda now: called.append(1), sender=lambda *a: None)
    assert code == 2 and called == [] and "BRIEFING_SMTP_USER" in capsys.readouterr().out


def test_success_prints_no_body_no_holdings_no_addresses(capsys):
    holdings = [{"종목코드": "5930", "수량": 1, "매입단가": 100.0}]
    sent = []
    code = R.run_send(False, now=WED, env=ENV, sender=lambda *a: sent.append(a),
                      collect_fn=lambda now: run_collect(now=now, holdings_loader=lambda: holdings, name_of=lambda c: "비밀종목명"))
    out = capsys.readouterr().out
    assert code == 0 and len(sent) == 1
    assert "비밀종목명" not in out and "example.com" not in out and "abcd" not in out and "5,000" not in out and "시황 기사" not in out
    assert "보유종목 1개" in out
    assert "비밀종목명" in sent[0][2] or "비밀종목명" in sent[0][3]  # 메일 본문에는 들어간다


def test_send_failure_prints_only_exception_class_not_message(capsys):
    def boom(*a):
        raise RuntimeError("Recipient address rejected: to@example.com password abcdefghijklmnop")

    code = R.run_send(False, now=WED, env=ENV, collect_fn=lambda now: run_collect(now=now), sender=boom)
    out = capsys.readouterr().out
    assert code == 1 and "RuntimeError" in out and "example.com" not in out and "abcdefgh" not in out


def test_collect_failure_is_also_quiet(capsys):
    def bad(now):
        raise ValueError("보유종목 비밀종목명 오류")

    assert R.run_send(False, now=WED, env=ENV, collect_fn=bad, sender=lambda *a: None) == 1
    assert "비밀종목명" not in capsys.readouterr().out


def test_check_mode_reports_only_presence_and_counts(capsys):
    env = {**ENV, "STOCK_TIMING_GITHUB_TOKEN": "ghp_SECRETTOKEN", "STOCK_TIMING_GIST_ID": "gist123"}
    code = R.run_check(now=WED, env=env, collect_fn=lambda now: run_collect(now=now, name_of=lambda c: "비밀종목명",
                                                                            holdings_loader=lambda: [{"종목코드": "5930", "수량": 1, "매입단가": 1.0}]))
    out = capsys.readouterr().out
    assert code == 0 and "BRIEFING_SMTP_USER=있음" in out and "STOCK_TIMING_GIST_ID=있음" in out
    for leaked in ("ghp_SECRETTOKEN", "gist123", "example.com", "abcd", "비밀종목명", "5,000", "시황 기사"):
        assert leaked not in out
    assert "메일은 보내지 않았습니다" in out


def test_check_mode_reports_missing_variables(capsys):
    R.run_check(now=WED, env={}, collect_fn=lambda now: run_collect(now=now))
    assert "BRIEFING_SMTP_PASSWORD=없음" in capsys.readouterr().out


# ---- Gist 환경변수 -------------------------------------------------------------------------

def test_gist_config_from_environment(monkeypatch):
    monkeypatch.delenv("STOCK_TIMING_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("STOCK_TIMING_GIST_ID", raising=False)
    assert F._gist_config() is None
    monkeypatch.setenv("STOCK_TIMING_GITHUB_TOKEN", "tok")
    assert F._gist_config() is None  # 둘 다 있어야 한다
    monkeypatch.setenv("STOCK_TIMING_GIST_ID", "gid")
    assert F._gist_config() == ("tok", "gid")
