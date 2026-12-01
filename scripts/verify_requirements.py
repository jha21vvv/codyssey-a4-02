"""One-click visual requirement verification runner for evaluators.

Usage:
    python scripts/verify_requirements.py
    python scripts/verify_requirements.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluator import InformationExtractionEvaluator, SentimentEvaluator  # noqa: E402
from src.info_extractor import InfoExtractor  # noqa: E402
from src.pipeline import RuleBasedNLPPipeline  # noqa: E402
from src.sentiment_analyzer import SentimentAnalyzer  # noqa: E402
from src.sentiment_lexicon import SentimentLexicon  # noqa: E402


def run_verification() -> dict[str, Any]:
    """Execute all assignment checks and return structured verification data."""
    t0 = time.perf_counter()

    extractor = InfoExtractor()
    lexicon = SentimentLexicon()
    analyzer = SentimentAnalyzer(lexicon=lexicon)
    pipeline = RuleBasedNLPPipeline(extractor=extractor, analyzer=analyzer)

    # Check 1: 5 IE patterns + normalization
    ie_demo_text = (
        "2024년 3월 15일에 결제한 1억 2천만원 계약 건($100 별도) 문의: "
        "Support@Example.Co.Kr, 01098765432, (02) 555-6666, https://help.example.kr/cs"
    )
    ie_demo = extractor.extract_all(ie_demo_text).to_dict()["summary"]
    check1_pass = all(len(ie_demo[k]) >= 1 for k in ("email", "phone", "date", "amount", "url"))

    # Check 2: Lexicon size (>=200 total, >=30 domain)
    check2_pass = lexicon.total_words >= 200 and lexicon.domain_word_count >= 30

    # Check 3: Sentiment rules (Base, Negation, Intensifier, Double Negation)
    rule_demos = {
        "positive_base": analyzer.analyze("배송이 빠르고 정말 만족스럽습니다").to_dict(),
        "post_negation": analyzer.analyze("품질이 좋지 않다").to_dict(),
        "intensifier_negation": analyzer.analyze("서비스가 매우 좋지 않다").to_dict(),
        "double_negation": analyzer.analyze("생각보다 나쁘지 않았다").to_dict(),
    }
    check3_pass = (
        rule_demos["positive_base"]["label"] == "positive"
        and rule_demos["post_negation"]["label"] == "negative"
        and rule_demos["intensifier_negation"]["score"] < rule_demos["post_negation"]["score"]
        and rule_demos["double_negation"]["label"] == "positive"
    )

    # Check 4: IE Evaluation (50+ sentences, 5+ failure cases)
    ie_eval = InformationExtractionEvaluator(extractor).evaluate_dataset()
    check4_pass = ie_eval["total_sentences"] >= 50 and ie_eval["failure_count"] >= 5

    # Check 5: Sentiment Evaluation (100+ samples, ablation improvement, 10+ misclassified)
    sa_eval = SentimentEvaluator(lexicon).evaluate_ablation()
    base_acc = next(r["accuracy"] for r in sa_eval["ablation"] if r["config_name"] == "baseline_lexicon_only")
    full_acc = next(r["accuracy"] for r in sa_eval["ablation"] if r["config_name"] == "full_rules")
    check5_pass = (
        sa_eval["total_samples"] >= 100
        and full_acc > base_acc
        and sa_eval["misclassified_count"] >= 10
    )

    # Check 6: Integrated Customer Inquiry Pipeline
    inquiry = (
        "2024-05-20에 주문한 50,000원 상품이 파손되어 매우 불만입니다. "
        "환불은 buyer@test.kr 또는 010-7777-8888, www.shop.kr/refund 로 처리해주세요."
    )
    pipe_demo = pipeline.process(inquiry).to_dict()
    check6_pass = (
        pipe_demo["sentiment"]["label"] == "negative"
        and len(pipe_demo["extraction"]["entities"]) == 5
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    checks = [
        {"id": "REQ-1", "name": "정규표현식 5대 패턴 추출 및 정규화", "passed": check1_pass},
        {
            "id": "REQ-2",
            "name": f"감성 사전 구축 (총 {lexicon.total_words}단어 / 도메인 {lexicon.domain_word_count}단어)",
            "passed": check2_pass,
        },
        {"id": "REQ-3", "name": "부정어·강조어·이중부정 규칙 동작 검증", "passed": check3_pass},
        {
            "id": "REQ-4",
            "name": f"IE 평가 ({ie_eval['total_sentences']}문장, F1={ie_eval['overall']['f1']:.4f}, 실패 {ie_eval['failure_count']}건)",
            "passed": check4_pass,
        },
        {
            "id": "REQ-5",
            "name": f"감성 평가 (NSMC {sa_eval['total_samples']}건, Baseline {base_acc:.3f} -> Full {full_acc:.3f})",
            "passed": check5_pass,
        },
        {"id": "REQ-6", "name": "고객 문의 통합 파이프라인 (IE + Sentiment)", "passed": check6_pass},
    ]

    return {
        "all_passed": all(c["passed"] for c in checks),
        "elapsed_ms": elapsed_ms,
        "checks": checks,
        "ie_demo_summary": ie_demo,
        "ie_overall": ie_eval["overall"],
        "ie_per_pattern": ie_eval["per_pattern"],
        "sentiment_ablation": sa_eval["ablation"],
        "rule_demos": {
            k: {"label": v["label"], "score": v["score"], "rules": v["applied_rules"]}
            for k, v in rule_demos.items()
        },
        "pipeline_demo": {
            "entities": pipe_demo["extraction"]["summary"],
            "sentiment_label": pipe_demo["sentiment"]["label"],
            "sentiment_score": pipe_demo["sentiment"]["score"],
        },
    }


def print_visual_report(data: dict[str, Any]) -> None:
    """Render clean ASCII table summary in terminal."""
    line = "=" * 78
    print(line)
    print("  [EVALUATOR RUNNER] NLP Mission 2 — 규칙 기반 정보 추출 & 감성 분석 검증 결과")
    print(line)
    for chk in data["checks"]:
        badge = "[PASS]" if chk["passed"] else "[FAIL]"
        print(f"  {badge} {chk['id']} | {chk['name']}")
    print("-" * 78)
    print("  1) IE 패턴별 정량 성능 (총 60문장)")
    print(f"     {'Pattern':<15} {'TP':>4} {'FP':>4} {'FN':>4} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for r in data["ie_per_pattern"] + [data["ie_overall"]]:
        print(
            f"     {r['pattern']:<15} {r['tp']:>4} {r['fp']:>4} {r['fn']:>4} "
            f"{r['precision']*100:>9.2f}% {r['recall']*100:>9.2f}% {r['f1']*100:>9.2f}%"
        )
    print("-" * 78)
    print("  2) 감성 분석 규칙 적용 전후 비교 (NSMC 500건)")
    print(f"     {'Config':<24} {'Acc':>9} {'Precision':>10} {'Recall':>9} {'F1':>9} {'Neutral':>8}")
    for r in data["sentiment_ablation"]:
        print(
            f"     {r['config_name']:<24} {r['accuracy']*100:>8.2f}% "
            f"{r['precision']*100:>9.2f}% {r['recall']*100:>8.2f}% "
            f"{r['f1']*100:>8.2f}% {r['neutral_count']:>8}"
        )
    print("-" * 78)
    print("  3) 통합 고객 문의 파이프라인 실시간 출력")
    print(f"     추출 엔티티 : {json.dumps(data['pipeline_demo']['entities'], ensure_ascii=False)}")
    print(
        f"     감성 판정   : {data['pipeline_demo']['sentiment_label']} "
        f"(score={data['pipeline_demo']['sentiment_score']})"
    )
    print(line)
    status = "ALL REQUIREMENTS VERIFIED (100% PASS)" if data["all_passed"] else "VERIFICATION FAILED"
    print(f"  최종 판정: {status} | 총 소요 시간: {data['elapsed_ms']} ms")
    print(line)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="평가자 원클릭 요구사항 검증 러너")
    parser.add_argument("--json", action="store_true", help="JSON 포맷으로 출력")
    args = parser.parse_args()

    result = run_verification()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_visual_report(result)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
