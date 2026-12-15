"""일일 브리핑 실행기.

  python -m briefing.run --preview            지금 자료로 브리핑을 만들어 화면에 텍스트로 보여주고 data/briefing_preview.html로 저장(메일은 보내지 않음)
  python -m briefing.run --preview --out 경로  HTML 저장 위치 지정

메일 발송은 아직 붙이지 않았다(사용자가 본문을 확인하고 발송 방식·받는 주소를 정한 뒤에 붙인다).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _pyarrow_compat  # noqa: F401,E402

from briefing.collect import collect  # noqa: E402
from briefing.render import render_html, render_text  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="일일 시장 브리핑")
    parser.add_argument("--preview", action="store_true", help="브리핑을 만들어 보여주고 HTML로 저장한다(발송 안 함)")
    parser.add_argument("--out", default=str(ROOT / "data" / "briefing_preview.html"))
    args = parser.parse_args(argv)
    if not args.preview:
        parser.error("지금은 --preview만 지원합니다(메일 발송은 아직 연결하지 않았습니다).")
    data = collect()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(data), encoding="utf-8")
    print(render_text(data))
    print(f"\n[HTML 미리보기 저장: {out}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
