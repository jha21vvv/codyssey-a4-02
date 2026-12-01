"""Evaluation module for Information Extraction and Sentiment Analysis."""

# [1차]: 최신 파이썬 타입 어노테이션의 지연 평가를 활성화합니다.
# [2차]: 설계도의 타입 이름표를 유연하게 읽도록 호환 스위치를 켭니다.
from __future__ import annotations

# [1차]: NSMC 탭 구분(TSV) 파일을 파싱하기 위해 표준 csv 모듈을 가져옵니다.
# [2차]: 엑셀 표처럼 탭으로 나뉜 리뷰 파일을 한 줄씩 읽어주는 리더기를 가져옵니다.
import csv

# [1차]: IE 테스트 데이터셋 JSON 파일을 읽기 위해 표준 json 모듈을 가져옵니다.
# [2차]: JSON으로 적힌 시험 문제지를 파이썬 리스트로 열어보는 도구를 가져옵니다.
import json

# [1차]: 다중 동일 엔티티 출현 시 정확한 TP/FP/FN 멀티셋 비교를 위해 Counter를 가져옵니다.
# [2차]: 한 문장에 같은 전화번호가 2번 나올 때도 개수를 정확히 세는 계수기를 가져옵니다.
from collections import Counter

# [1차]: OS 독립적 경로 조작을 위해 Path를 가져옵니다.
# [2차]: 윈도우/맥 상관없이 데이터 파일 주소를 안전하게 다루는 지도를 가져옵니다.
from pathlib import Path

# [1차]: JSON 리포트 딕셔너리의 범용 값 타입을 표현하기 위해 Any를 가져옵니다.
# [2차]: 숫자·문자·리스트가 섞인 성적표 딕셔너리용 만능 라벨을 가져옵니다.
from typing import Any

# [1차]: 정보 추출기, 평가 지표 데이터클래스, 감성 분석기, 감성 사전 클래스를 가져옵니다.
# [2차]: 시험을 치를 학생들(추출기·분석기)과 성적표 양식을 불러옵니다.
from src.info_extractor import InfoExtractor
from src.models import PatternMetrics, SentimentMetrics
from src.sentiment_analyzer import SentimentAnalyzer
from src.sentiment_lexicon import SentimentLexicon

# [1차]: 프로젝트 루트 기준 data/ 폴더 경로를 계산합니다.
# [2차]: 시험 문제지가 보관된 data/ 창고 주소를 고정합니다.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# [1차]: 정규표현식 정보 추출기의 패턴별 Precision/Recall/F1과 실패 사례를 집계하는 평가기입니다.
# [2차]: 정보 추출 스캐너에게 60문제 시험을 보게 하고 오답 노트를 자동으로 만들어 주는 채점관입니다.
class InformationExtractionEvaluator:
    """Evaluates regex IE precision, recall, F1, and collects failure cases."""

    # [1차]: 과제에서 요구하는 5대 정보 추출 패턴 상수 튜플을 정의합니다.
    # [2차]: 시험 과목 5개(이메일, 전화번호, 날짜, 금액, URL)를 고정합니다.
    PATTERNS = ("email", "phone", "date", "amount", "url")

    # [1차]: 평가 대상 InfoExtractor 인스턴스를 주입받거나 기본 인스턴스를 생성합니다.
    # [2차]: 채점할 스캐너를 받아오며, 안 주면 기본 스캐너를 데려옵니다.
    def __init__(self, extractor: InfoExtractor | None = None) -> None:
        self.extractor = extractor or InfoExtractor()

    # [1차]: 정답 레이블이 포함된 JSON 테스트셋을 순회하며 패턴별/전체(Micro) 지표와 실패 사례를 산출합니다.
    # [2차]: 60개 시험 문장을 하나씩 풀게 한 뒤, 정답지와 비교해 과목별 점수와 오답 노트를 반환합니다.
    def evaluate_dataset(
        self, dataset_path: Path | None = None
    ) -> dict[str, Any]:
        """Evaluate IE performance on a labeled JSON test dataset."""
        # [1차]: 지정 경로가 없으면 기본 ie_test_dataset.json을 사용합니다.
        # [2차]: 별도 시험지를 안 주면 기본 60문제 시험지를 꺼냅니다.
        path = dataset_path or (DEFAULT_DATA_DIR / "ie_test_dataset.json")
        samples: list[dict[str, Any]] = json.loads(
            path.read_text(encoding="utf-8")
        )

        # [1차]: 5대 패턴별 TP/FP/FN 누적 카운터와 실패 사례 목록을 초기화합니다.
        # [2차]: 과목별 맞힌 수/헛짚은 수/놓친 수 집계표와 오답 노트를 비워 준비합니다.
        counts: dict[str, dict[str, int]] = {
            p: {"tp": 0, "fp": 0, "fn": 0} for p in self.PATTERNS
        }
        failure_cases: list[dict[str, Any]] = []

        # [1차]: 각 테스트 문장에 대해 추출 결과를 정답 멀티셋(Counter)과 비교합니다.
        # [2차]: 1번 문제부터 60번 문제까지 차례로 채점합니다.
        for sample in samples:
            text = sample["text"]
            expected_list = sample.get("expected", [])
            result = self.extractor.extract_all(text)

            # [1차]: (엔티티 타입, 정규화 문자열) 튜플의 출현 횟수를 Counter로 집계합니다.
            # [2차]: 정답지에 적힌 정답 개수와 스캐너가 뽑아낸 답 개수를 각각 주머니에 세어 담습니다.
            exp_counter = Counter(
                (item["entity_type"], item["normalized"])
                for item in expected_list
            )
            pred_counter = Counter(
                (e.entity_type, e.normalized) for e in result.entities
            )

            # [1차]: 정답과 예측의 합집합 키를 순회하며 TP=min, FP=초과예측, FN=미탐지를 계산합니다.
            # [2차]: 양쪽 주머니를 비교해 겹치면 정답(TP), 쓸데없이 더 뽑았으면 오탐(FP), 못 뽑았으면 누락(FN)으로 기록합니다.
            all_keys = set(exp_counter.keys()) | set(pred_counter.keys())
            sample_fps: list[tuple[str, str]] = []
            sample_fns: list[tuple[str, str]] = []

            for key in all_keys:
                etype = key[0]
                if etype not in counts:
                    continue
                exp_n = exp_counter.get(key, 0)
                pred_n = pred_counter.get(key, 0)
                tp = min(exp_n, pred_n)
                fp = max(0, pred_n - exp_n)
                fn = max(0, exp_n - pred_n)
                counts[etype]["tp"] += tp
                counts[etype]["fp"] += fp
                counts[etype]["fn"] += fn
                if fp > 0:
                    sample_fps.append(key)
                if fn > 0:
                    sample_fns.append(key)

            # [1차]: FP 또는 FN이 1건이라도 발생하면 원인 분석용 실패 사례 리스트에 상세 정보를 기록합니다.
            # [2차]: 틀린 문제가 나오면 원문·정답·예측·비고를 오답 노트에 빠짐없이 적어둡니다.
            if sample_fps or sample_fns:
                failure_cases.append(
                    {
                        "id": sample.get("id", ""),
                        "category": sample.get("category", ""),
                        "text": text,
                        "expected": expected_list,
                        "predicted": [
                            {
                                "entity_type": e.entity_type,
                                "normalized": e.normalized,
                            }
                            for e in result.entities
                        ],
                        "false_positives": [
                            {"entity_type": t, "normalized": v}
                            for t, v in sample_fps
                        ],
                        "false_negatives": [
                            {"entity_type": t, "normalized": v}
                            for t, v in sample_fns
                        ],
                        "note": sample.get("note", ""),
                    }
                )

        # [1차]: 5대 패턴 각각의 PatternMetrics 객체와 전체 합산(Micro-average) 지표를 생성합니다.
        # [2차]: 과목별 성적표 5장과 전체 총합 성적표 1장을 계산합니다.
        per_pattern = [
            PatternMetrics(
                pattern=p,
                tp=counts[p]["tp"],
                fp=counts[p]["fp"],
                fn=counts[p]["fn"],
            )
            for p in self.PATTERNS
        ]

        total_tp = sum(m.tp for m in per_pattern)
        total_fp = sum(m.fp for m in per_pattern)
        total_fn = sum(m.fn for m in per_pattern)
        overall = PatternMetrics(
            pattern="overall_micro", tp=total_tp, fp=total_fp, fn=total_fn
        )

        # [1차]: 최종 IE 정량 평가 리포트 딕셔너리를 반환합니다.
        # [2차]: 총 문항 수, 과목별 점수, 종합 점수, 오답 노트를 한 묶음으로 돌려줍니다.
        return {
            "total_sentences": len(samples),
            "per_pattern": [m.to_dict() for m in per_pattern],
            "overall": overall.to_dict(),
            "failure_count": len(failure_cases),
            "failure_cases": failure_cases,
        }


# [1차]: NSMC 레이블 데이터셋으로 감성 분석기의 규칙 적용 전후(Ablation) 성능을 비교 평가하는 클래스입니다.
# [2차]: 감성 채점관에게 네이버 영화 리뷰 500문제를 풀게 하고, 규칙을 켰을 때와 껐을 때 점수 차이를 비교하는 평가관입니다.
class SentimentEvaluator:
    """Evaluates rule-based sentiment analysis across rule ablation settings."""

    # [1차]: 감성 사전을 1회만 로드하여 4가지 Ablation 설정이 공유하도록 초기화합니다.
    # [2차]: 두꺼운 감성사전 책자를 한 번만 펼쳐두고 4번의 실험에서 함께 돌려 봅니다(속도 최적화).
    def __init__(self, lexicon: SentimentLexicon | None = None) -> None:
        self.lexicon = lexicon or SentimentLexicon()

    # [1차]: 탭 구분(TSV) NSMC 평가 파일을 읽어 딕셔너리 리스트로 반환합니다.
    # [2차]: 영화 리뷰 500줄이 적힌 시험지를 읽어 메모리에 올립니다.
    def load_nsmc_tsv(
        self, dataset_path: Path | None = None
    ) -> list[dict[str, str]]:
        """Load NSMC evaluation TSV (id, document, label)."""
        path = dataset_path or (DEFAULT_DATA_DIR / "nsmc_eval_500.tsv")
        rows: list[dict[str, str]] = []
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                rows.append(row)
        return rows

    # [1차]: 특정 규칙 조합으로 SentimentAnalyzer를 생성해 전체 샘플을 채점하고 지표 및 오분류 사례를 반환합니다.
    # [2차]: 정해진 규칙 스위치 조합으로 500문제를 채점해 성적표와 오답 노트를 만듭니다.
    def evaluate_single_config(
        self,
        samples: list[dict[str, str]],
        config_name: str,
        use_negation: bool,
        use_intensifier: bool,
        use_double_negation: bool,
        use_contrast: bool,
        collect_errors: bool = False,
    ) -> tuple[SentimentMetrics, list[dict[str, Any]]]:
        """Run evaluation for one rule configuration."""
        analyzer = SentimentAnalyzer(
            lexicon=self.lexicon,
            use_negation=use_negation,
            use_intensifier=use_intensifier,
            use_double_negation=use_double_negation,
            use_contrast=use_contrast,
        )

        # [1차]: 혼동행렬(TP/TN/FP/FN)과 중립 예측 카운터를 0으로 초기화합니다.
        # [2차]: 정답/오답/모르겠음(중립) 카운터를 0으로 맞춥니다.
        tp = tn = fp = fn = neutral_count = 0
        errors: list[dict[str, Any]] = []

        # [1차]: 각 리뷰를 분석하여 이진 정답(1=positive, 0=negative)과 대조합니다.
        # [2차]: 리뷰 한 줄씩 채점하며 정답과 비교합니다.
        for row in samples:
            text = row["document"]
            true_label = "positive" if row["label"] == "1" else "negative"
            res = analyzer.analyze(text)
            pred_label = res.label

            # [1차]: 중립(0점) 예측은 이진 분류 정답과 불일치하므로 엄격하게 오답(FN/FP)으로 집계합니다.
            # [2차]: "모르겠음(중립)"은 맞힌 것으로 봐주지 않고 정직하게 오답으로 채점합니다.
            if pred_label == "neutral":
                neutral_count += 1
                if true_label == "positive":
                    fn += 1
                else:
                    fp += 1
            elif pred_label == "positive" and true_label == "positive":
                tp += 1
            elif pred_label == "negative" and true_label == "negative":
                tn += 1
            elif pred_label == "positive" and true_label == "negative":
                fp += 1
            else:
                fn += 1

            # [1차]: 오분류 수집 옵션이 켜져 있고 틀렸다면 원문·점수·매칭 토큰·적용 규칙을 기록합니다.
            # [2차]: 최종 모델이 틀린 문제는 왜 틀렸는지 분석할 수 있게 오답 노트에 기록합니다.
            if collect_errors and pred_label != true_label:
                errors.append(
                    {
                        "id": row.get("id", ""),
                        "text": text,
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "score": round(res.score, 3),
                        "matched_tokens": [
                            f"{t.surface}({t.final_score:+.1f})"
                            for t in res.matched_tokens
                        ],
                        "applied_rules": res.applied_rules,
                    }
                )

        # [1차]: SentimentMetrics 객체와 오분류 목록을 튜플로 반환합니다.
        # [2차]: 이번 실험의 성적표와 오답 노트를 돌려줍니다.
        metrics = SentimentMetrics(
            config_name=config_name,
            total=len(samples),
            correct=tp + tn,
            tp=tp,
            tn=tn,
            fp=fp,
            fn=fn,
            neutral_count=neutral_count,
        )
        return metrics, errors

    # [1차]: 기본 사전만 / +부정어 / +강조어 / 전체 규칙 4가지 설정을 순차 실행해 비교 리포트를 생성합니다.
    # [2차]: 규칙을 하나도 안 켰을 때부터 다 켰을 때까지 4단계 성적표를 나란히 비교해 줍니다.
    def evaluate_ablation(
        self, dataset_path: Path | None = None
    ) -> dict[str, Any]:
        """Compare baseline (lexicon only) vs negation/intensifier/full rules."""
        samples = self.load_nsmc_tsv(dataset_path)

        configs = [
            ("baseline_lexicon_only", False, False, False, False),
            ("with_negation", True, False, False, False),
            ("with_intensifier", False, True, False, False),
            ("full_rules", True, True, True, True),
        ]

        results: list[dict[str, Any]] = []
        full_errors: list[dict[str, Any]] = []

        for name, neg, inten, dneg, cont in configs:
            metrics, errs = self.evaluate_single_config(
                samples=samples,
                config_name=name,
                use_negation=neg,
                use_intensifier=inten,
                use_double_negation=dneg,
                use_contrast=cont,
                collect_errors=(name == "full_rules"),
            )
            results.append(metrics.to_dict())
            if name == "full_rules":
                full_errors = errs

        # [1차]: 전체 샘플 수, 사전 크기, 4단계 Ablation 지표, 상위 20개 오분류 샘플을 반환합니다.
        # [2차]: 실험 결과 요약표와 대표 오답 사례 20건을 최종 리포트로 묶어 반환합니다.
        return {
            "total_samples": len(samples),
            "lexicon_total_words": self.lexicon.total_words,
            "domain_word_count": self.lexicon.domain_word_count,
            "ablation": results,
            "misclassified_count": len(full_errors),
            "sample_misclassified": full_errors[:20],
        }
