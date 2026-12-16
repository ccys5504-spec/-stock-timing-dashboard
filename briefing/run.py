"""일일 브리핑 실행기.

  python -m briefing.run --preview            지금 자료로 브리핑을 만들어 화면에 텍스트로 보여주고 data/briefing_preview.html로 저장(메일은 안 보냄)
  python -m briefing.run --preview --out 경로  HTML 저장 위치 지정
  python -m briefing.run --check              발송 없이 점검: 설정 변수 유무와 각 구역이 채워지는지만 개수로 보고(내용은 출력 안 함 — 공개 로그용)
  python -m briefing.run --send               브리핑을 만들어 메일로 발송(환경변수 BRIEFING_SMTP_USER/PASSWORD/TO 필요, briefing/send.py 참고)
  python -m briefing.run --send --force       휴장일이어도 발송

⚠️ --send는 공개 저장소의 GitHub Actions에서 돌리는 것을 전제로 한다: 로그가 공개되므로 본문·보유종목·주소를 화면에 절대 찍지 않고,
   실패해도 예외 클래스 이름만 출력한다(메시지에 주소 등이 섞일 수 있음).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _pyarrow_compat  # noqa: F401,E402

from briefing.collect import collect  # noqa: E402
from briefing.render import render_html, render_text  # noqa: E402
from briefing.send import (SendConfigError, build_subject, config_from_env, market_closed_reason,  # noqa: E402
                           send_email)
from data.market_info import KST  # noqa: E402


def run_send(force: bool, now: dt.datetime | None = None, env=None, collect_fn=collect, sender=send_email) -> int:
    now = now or dt.datetime.now(KST)
    if not force:
        reason = market_closed_reason(now.date())
        if reason:
            print(f"오늘은 {reason}이라 브리핑을 보내지 않습니다(--force로 강제 발송 가능).")
            return 0
    try:
        cfg = config_from_env(env) if env is not None else config_from_env()
    except SendConfigError as e:
        print(f"설정 오류: {e}")  # 변수 이름만 담긴 메시지라 공개 로그에 남아도 안전하다
        return 2
    try:
        data = collect_fn(now=now)
        sender(cfg, build_subject(data), render_text(data), render_html(data))
    except Exception as e:  # noqa: BLE001
        print(f"발송 실패: {type(e).__name__}, 단계={getattr(e, 'stage', '수집/작성')} (자세한 내용은 공개 로그에 남기지 않습니다. 같은 환경에서 --preview로 확인하세요.)")
        return 1
    m = data["mood"]
    print(f"발송 완료 (간밤 분위기: {m['label'] if m else '산출 불가'}, 보유종목 {len(data['holdings'])}개 반영, 구역 오류 {len(data['errors'])}건)")
    return 0


def run_check(now: dt.datetime | None = None, env=None, collect_fn=collect) -> int:
    """메일을 보내지 않고 준비 상태만 점검한다. 출력은 개수와 변수 이름뿐이라 공개 로그에 남아도 안전하다."""
    import os
    env = os.environ if env is None else env
    names = ("BRIEFING_SMTP_USER", "BRIEFING_SMTP_PASSWORD", "BRIEFING_TO", "STOCK_TIMING_GITHUB_TOKEN", "STOCK_TIMING_GIST_ID")
    print("환경변수: " + ", ".join(f"{n}={'있음' if env.get(n) else '없음'}" for n in names))
    pw = "".join(str(env.get("BRIEFING_SMTP_PASSWORD") or "").split())
    if pw:  # 값 자체는 찍지 않고 형식만 알려준다(Gmail 앱 비밀번호는 영문 소문자 16자)
        print(f"비밀번호 형식: 공백 제거 후 {len(pw)}자, 영문 소문자만={pw.isalpha() and pw.islower()}, ASCII={pw.isascii()}, "
              f"구성: 소문자 {sum(c.islower() for c in pw)}·대문자 {sum(c.isupper() for c in pw)}·숫자 {sum(c.isdigit() for c in pw)}·기타 {sum(not c.isalnum() for c in pw)}")
    user = str(env.get("BRIEFING_SMTP_USER") or "")
    if user:
        print(f"보내는 주소 형식: gmail.com 주소={user.strip().lower().endswith('@gmail.com')}, 공백 포함={user != user.strip() or ' ' in user}")
    to = str(env.get("BRIEFING_TO") or "")
    if to:
        import re
        ok = all(re.fullmatch(r"[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+", a.strip()) for a in re.split(r"[,;]", to) if a.strip())
        print(f"받는 주소 형식: 올바른 이메일 모양={ok}, 주소 개수={len([a for a in re.split(r'[,;]', to) if a.strip()])}, 공백·줄바꿈 포함={to != to.strip() or chr(10) in to}")
    gid = str(env.get("STOCK_TIMING_GIST_ID") or "")
    gtok = str(env.get("STOCK_TIMING_GITHUB_TOKEN") or "")
    if gid or gtok:  # 값은 찍지 않고 모양만: Gist ID는 영숫자 20~40자, 토큰은 종류(접두어)와 길이
        kind = next((k for k in ("github_pat_", "ghp_", "gho_", "ghs_") if gtok.startswith(k)), "알 수 없음")
        print(f"Gist 설정 형식: ID {len(gid)}자(영숫자만={gid.isalnum()}), 토큰 종류={kind}, 토큰 {len(gtok)}자, 공백 포함={gid != gid.strip() or gtok != gtok.strip()}")
    now = now or dt.datetime.now(KST)
    print(f"오늘 휴장 여부: {market_closed_reason(now.date()) or '아님'}")
    try:
        data = collect_fn(now=now)
    except Exception as e:  # noqa: BLE001
        print(f"수집 실패: {type(e).__name__}")
        return 1
    ok = lambda d: sum(1 for i in d.values() if i.last is not None)  # noqa: E731
    print(f"지표: 간밤 미국 {ok(data['overnight'])}/{len(data['overnight'])}, 선물 {ok(data['futures'])}/{len(data['futures'])}, "
          f"환율·원자재 {ok(data['macro'])}/{len(data['macro'])}, 한국 {ok(data['korea'])}/{len(data['korea'])}")
    m = data["mood"]
    print(f"분위기 점수: {m['label'] if m else '산출 불가'} / 코스피 요약 {len(data['market_lines'])}줄")
    print(f"보유종목 {len(data['holdings'])}개 반영, 뉴스 구역 {sum(1 for v in data['news'].values() if v[0])}/{len(data['news'])}개 채워짐")
    print(f"구역 오류: {sorted(data['errors']) or '없음'}")
    print("점검 완료. 메일은 보내지 않았습니다.")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="일일 시장 브리핑")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true", help="브리핑을 만들어 보여주고 HTML로 저장한다(발송 안 함)")
    mode.add_argument("--send", action="store_true", help="브리핑을 메일로 발송한다")
    mode.add_argument("--check", action="store_true", help="발송 없이 설정과 수집 상태만 점검한다(내용 출력 없음)")
    parser.add_argument("--force", action="store_true", help="휴장일이어도 발송한다(--send와 함께)")
    parser.add_argument("--out", default=str(ROOT / "data" / "briefing_preview.html"))
    args = parser.parse_args(argv)
    if args.check:
        return run_check()
    if args.send:
        return run_send(args.force)
    data = collect()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(data), encoding="utf-8")
    print(render_text(data))
    print(f"\n[HTML 미리보기 저장: {out}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
