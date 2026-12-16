"""브리핑 메일 발송(Gmail SMTP)과 발송 여부 판단(휴장일).

발송 계정 정보는 환경변수로만 받는다(GitHub Actions의 Secrets에서 주입). 코드·로그·오류 메시지에 값이 찍히지 않게 한다:
  BRIEFING_SMTP_USER      보내는 Gmail 주소
  BRIEFING_SMTP_PASSWORD  Gmail '앱 비밀번호'(16자리, 계정 비밀번호가 아님)
  BRIEFING_TO             받는 주소(없으면 보내는 주소 = 나에게 보내기)
"""
from __future__ import annotations

import datetime as dt
import os
import smtplib
import ssl
from dataclasses import dataclass, field
from email.message import EmailMessage

SMTP_HOST, SMTP_PORT = "smtp.gmail.com", 465
WEEKDAYS = "월화수목금토일"
FIXED_CLOSED = {(5, 1): "근로자의 날(증시 휴장)", (12, 31): "연말 폐장일(증시 휴장)"}


class SendConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class MailConfig:
    user: str
    password: str = field(repr=False)  # repr에 찍혀도 값이 새지 않게
    to: str = ""

    @property
    def recipient(self) -> str:
        return self.to or self.user


def config_from_env(env=os.environ) -> MailConfig:
    user = (env.get("BRIEFING_SMTP_USER") or "").strip()
    password = (env.get("BRIEFING_SMTP_PASSWORD") or "").replace(" ", "").strip()  # 앱 비밀번호는 4칸씩 띄어 보여서 공백이 섞일 수 있다
    missing = [n for n, v in (("BRIEFING_SMTP_USER", user), ("BRIEFING_SMTP_PASSWORD", password)) if not v]
    if missing:
        raise SendConfigError("발송 설정이 비어 있습니다: " + ", ".join(missing))
    return MailConfig(user=user, password=password, to=(env.get("BRIEFING_TO") or "").strip())


def build_subject(data: dict) -> str:
    n = data["now"]
    m = data.get("mood")
    tail = f"간밤 분위기: {m['label']}" if m else "간밤 분위기: 산출 불가"
    return f"[일일 브리핑] {n:%m/%d}({WEEKDAYS[n.weekday()]}) · {tail}"


def build_message(cfg: MailConfig, subject: str, text: str, html: str) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, cfg.user, cfg.recipient
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    return msg


def send_email(cfg: MailConfig, subject: str, text: str, html: str, smtp_factory=None) -> None:
    msg = build_message(cfg, subject, text, html)
    factories = [smtp_factory] if smtp_factory else [_connect_ssl, _connect_starttls]
    last: Exception | None = None
    for factory in factories:
        stage = "연결"
        try:
            with factory() as smtp:
                stage = "로그인"
                smtp.login(cfg.user, cfg.password)
                stage = "전송"
                smtp.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError as e:  # 비밀번호 문제는 다른 포트로 바꿔도 같다
            e.stage = stage  # type: ignore[attr-defined]
            raise
        except Exception as e:  # noqa: BLE001 — 연결 계열 오류는 다음 방식(587 STARTTLS)으로 한 번 더 시도
            e.stage = stage  # type: ignore[attr-defined]
            last = e
    assert last is not None
    raise last


def _connect_ssl() -> smtplib.SMTP:
    return smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=30, context=ssl.create_default_context())


def _connect_starttls() -> smtplib.SMTP:
    s = smtplib.SMTP(SMTP_HOST, 587, timeout=30)
    s.ehlo()
    s.starttls(context=ssl.create_default_context())
    s.ehlo()
    return s


def market_closed_reason(day: dt.date) -> str | None:
    """오늘 한국 증시가 쉬는 날이면 이유를, 아니면 None. 임시공휴일 등 라이브러리가 모르는 휴장은 걸러내지 못한다."""
    if day.weekday() >= 5:
        return "주말"
    if (day.month, day.day) in FIXED_CLOSED:
        return FIXED_CLOSED[(day.month, day.day)]
    try:
        import holidays
        name = holidays.KR(years=day.year).get(day)
    except Exception:  # noqa: BLE001 — 라이브러리가 없거나 실패하면 판단하지 않고 보낸다(안 오는 것보다 한 번 더 오는 편이 낫다)
        return None
    return f"공휴일({name})" if name else None
