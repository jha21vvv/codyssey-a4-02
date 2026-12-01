"""Interactive sample demo runner for visitors and evaluators.

Usage:
    python scripts/demo_sample.py --list
    python scripts/demo_sample.py 1
    python scripts/demo_sample.py --nsmc 0
    python scripts/demo_sample.py --ie IE-A02
    python scripts/demo_sample.py --text "직접 입력할 문장"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import RuleBasedNLPPipeline  # noqa: E402

DATA_DIR = ROOT_DIR / "data"

DEMO_SAMPLES: dict[int, dict[str, str]] = {
    1: {
        "title": "고객 환불 불만 문의 (강조어 + 후위부정 + 이중부정 + 5대 엔티티)",
        "text": (
            "2024-05-20 주문한 50,000원 상품이 파손되어 매우 불만입니다. "
            "배송 속도는 나쁘지 않았지만 품질이 좋지 않아요. "
            "환불 안내는 buyer@test.kr 또는 010-7777-8888, www.shop.kr/refund 로 주세요."
        ),
    },
    2: {
        "title": "고객 만족 감사 문의 (긍정 도메인 어휘 + 5대 엔티티)",
        "text": (
            "2024년 3월 15일에 결제한 35,000원 제품이 빠른배송으로 도착했고 정말 만족스럽습니다! "
            "재구매 의사 100%입니다. 영수증은 happy.user@korea.co.kr / 01098765432, "
            "https://shop.korea.co.kr/receipt 로 부탁드립니다."
        ),
    },
    3: {
        "title": "기업 B2B 계약 문의 (한글 복합 금액 1억 2천만원 + 외화 $1,250.50)",
        "text": (
            "2025/01/10 계약 예정인 총액 1억 2천만원 프로젝트(해외 라이선스 $1,250.50 별도) "
            "견적서가 생각보다 나쁘지 않았습니다. 담당자: B2B_Team@company.io, "
            "(02) 555-6666, https://portal.company.io/quote?id=2025"
        ),
    },
    4: {
        "title": "역접 접속사 포함 고객 후기 (앞절 긍정 + '하지만' 뒤절 강한 부정)",
        "text": (
            "2024.08.01 구매한 120,000원 이어폰은 디자인은 좋지만 음질이 최악이고 앱이 먹통입니다. "
            "AS 문의: cs-help@audio.kr, 1588-1234, https://audio.kr/as"
        ),
    },
    5: {
        "title": "해외 로밍 고객 문의 (+82 국제번호 + 영문 날짜 + 유로화)",
        "text": (
            "Jan 15, 2024 유럽 현지에서 €50 결제한 로밍 요금이 너무 비싸고 서비스가 불친절합니다. "
            "확인 메일은 global@roam.net, 연락처 +82-10-4444-5555, http://roam.net:8080/bill"
        ),
    },
}


def _load_nsmc_sample(key: str) -> tuple[str, str, str | None]:
    """Load an NSMC review by 0-based index or document ID."""
    path = DATA_DIR / "nsmc_eval_500.tsv"
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    if key.isdigit() and int(key) < len(rows):
        row = rows[int(key)]
        truth = "positive (별점 9~10)" if row["label"] == "1" else "negative (별점 1~4)"
        return f"NSMC #{key} (id={row['id']})", row["document"], truth

    for row in rows:
        if row["id"] == key:
            truth = "positive (별점 9~10)" if row["label"] == "1" else "negative (별점 1~4)"
            return f"NSMC (id={row['id']})", row["document"], truth

    raise ValueError(f"NSMC 샘플을 찾을 수 없습니다: {key} (0~{len(rows)-1} 또는 리뷰 ID 입력)")


def _load_ie_sample(sample_id: str) -> tuple[str, str, str | None]:
    """Load an IE test dataset sentence by ID (e.g., IE-A02)."""
    path = DATA_DIR / "ie_test_dataset.json"
    rows: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        if row["id"].upper() == sample_id.upper():
            exp_str = json.dumps(row["expected"], ensure_ascii=False)
            return f"IE 테스트셋 ({row['id']} / {row['category']})", row["text"], exp_str
    raise ValueError(f"IE 샘플 ID를 찾을 수 없습니다: {sample_id} (예: IE-E01, IE-A02)")


def print_demo_card(title: str, text: str, ground_truth: str | None = None) -> None:
    """Run integrated pipeline and print a clean visual demo card."""
    pipeline = RuleBasedNLPPipeline()
    res = pipeline.process(text).to_dict()
    summary = res["extraction"]["summary"]
    senti = res["sentiment"]

    label_kr = {
        "positive": "긍정 (positive)",
        "negative": "부정 (negative)",
        "neutral": "중립 (neutral)",
    }.get(senti["label"], senti["label"])

    bar = "=" * 76
    print(bar)
    print(f"  [LIVE DEMO] {title}")
    print(bar)
    print("  [1] 원문 (Original Text)")
    print(f"      {text}")
    if ground_truth:
        print(f"      (참고 정답지: {ground_truth})")
    print("-" * 76)
    print("  [2] 엔티티 5종 추출 결과 (Normalized Entities)")
    print(f"      - 이메일   (email)  : {summary['email']}")
    print(f"      - 전화번호 (phone)  : {summary['phone']}")
    print(f"      - 날짜     (date)   : {summary['date']}")
    print(f"      - 금액     (amount) : {summary['amount']}")
    print(f"      - 링크     (url)    : {summary['url']}")
    print("-" * 76)
    print("  [3] 감성 분류 결과 (Sentiment Analysis)")
    print(f"      - 최종 판정 : {label_kr}")
    print(f"      - 감성 점수 : 최종 {senti['score']:+.2f}점 (규칙 적용 전 원점수: {senti['raw_score']:+.2f}점)")
    print(f"      - 적용 규칙 : {senti['applied_rules'] or ['없음']}")
    print("      - 토큰 근거 :")
    if senti["matched_tokens"]:
        for tok in senti["matched_tokens"]:
            rules = f" ← {', '.join(tok['rules_applied'])}" if tok["rules_applied"] else ""
            print(
                f"          * '{tok['surface']}' -> 사전 '{tok['matched_word']}' "
                f"(기본 {tok['base_score']:+.1f} -> 최종 {tok['final_score']:+.1f}){rules}"
            )
    else:
        print("          * (감성 사전에 매칭된 토큰 없음 -> 중립)")
    print(bar)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="샘플 번호/문서 ID로 원문 + 엔티티 5종 + 감성 분류 결과를 즉시 시연합니다."
    )
    parser.add_argument(
        "sample_no",
        nargs="?",
        type=int,
        help="내장 고객 문의 시연 샘플 번호 (1~5)",
    )
    parser.add_argument("--list", action="store_true", help="내장 시연 샘플 목록(1~5) 보기")
    parser.add_argument("--nsmc", type=str, help="NSMC 리뷰 번호(0~499) 또는 리뷰 ID")
    parser.add_argument("--ie", type=str, help="IE 테스트 문장 ID (예: IE-A02, IE-P07)")
    parser.add_argument("--text", type=str, help="직접 입력한 문장으로 즉시 시연")
    args = parser.parse_args()

    if args.list:
        print("내장 시연 샘플 목록 (실행 예: python scripts/demo_sample.py 1)")
        for num, info in DEMO_SAMPLES.items():
            print(f"  [{num}] {info['title']}")
        return 0

    if args.nsmc is not None:
        title, text, truth = _load_nsmc_sample(args.nsmc)
        print_demo_card(title, text, truth)
    elif args.ie is not None:
        title, text, truth = _load_ie_sample(args.ie)
        print_demo_card(title, text, truth)
    elif args.text is not None:
        print_demo_card("사용자 직접 입력 시연", args.text)
    else:
        num = args.sample_no if args.sample_no is not None else 1
        if num not in DEMO_SAMPLES:
            print(f"유효하지 않은 샘플 번호입니다: {num} (1~{len(DEMO_SAMPLES)} 사이 입력)")
            return 1
        sample = DEMO_SAMPLES[num]
        print_demo_card(f"샘플 #{num} — {sample['title']}", sample["text"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
