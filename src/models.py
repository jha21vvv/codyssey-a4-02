"""Data models for rule-based information extraction and sentiment analysis."""

# [1차]: 지연된 타입 힌트 평가를 활성화하여 전방 참조 및 파이썬 3.10+ 유니온 표기를 지원합니다.
# [2차]: 설계도에 적힌 타입 이름을 유연하게 해석하도록 스위치를 켭니다.
from __future__ import annotations

# [1차]: 보일러플레이트 없이 불변/가변 구조체를 정의하기 위해 dataclass와 field를 가져옵니다.
# [2차]: 생성자(__init__)를 일일이 안 써도 자동으로 만들어 주는 데이터 상자 틀을 가져옵니다.
from dataclasses import dataclass, field

# [1차]: JSON 직렬화 딕셔너리의 다양한 값 타입을 표현하기 위해 Any를 가져옵니다.
# [2차]: 숫자·문자·리스트 등 무엇이든 담을 수 있는 만능 라벨(Any)을 가져옵니다.
from typing import Any


# [1차]: frozen=True 불변 데이터클래스로 추출된 단일 엔티티의 원문·정규화값·위치·메타데이터를 보관합니다.
# [2차]: 한 번 뽑아낸 정보(예: 전화번호)를 실수로 고치지 못하게 투명 아크릴 케이스에 봉인합니다.
@dataclass(frozen=True)
class ExtractedEntity:
    """Single extracted and normalized entity from text."""

    entity_type: str
    raw_text: str
    normalized: str
    start: int
    end: int
    # [1차]: 가변 기본값 공유 버그를 막기 위해 default_factory=dict로 인스턴스마다 새 딕셔너리를 생성합니다.
    # [2차]: 상자마다 공용 메모지를 쓰지 않고 새 메모지를 한 장씩 따로 넣어줍니다.
    metadata: dict[str, Any] = field(default_factory=dict)

    # [1차]: 엔티티 필드를 JSON 직렬화 가능한 일반 dict로 변환합니다.
    # [2차]: 아크릴 케이스 속 정보를 택배 송장(딕셔너리) 형식으로 옮겨 적습니다.
    def to_dict(self) -> dict[str, Any]:
        """Serialize entity to a JSON-friendly dictionary."""
        return {
            "entity_type": self.entity_type,
            "raw_text": self.raw_text,
            "normalized": self.normalized,
            "start": self.start,
            "end": self.end,
            "metadata": dict(self.metadata),
        }


# [1차]: 한 문장에서 추출된 모든 엔티티 목록을 보유하고 타입별 조회·요약을 제공하는 데이터클래스입니다.
# [2차]: 한 통의 고객 문의에서 뽑아낸 정보 카드들을 모아두는 정리 바인더입니다.
@dataclass
class ExtractionResult:
    """Collection of extracted entities grouped by pattern type."""

    text: str
    entities: list[ExtractedEntity] = field(default_factory=list)

    # [1차]: 리스트 컴프리헨션으로 특정 entity_type(예: 'email')에 해당하는 엔티티만 필터링합니다.
    # [2차]: 바인더에서 "이메일 카드만 쏙 빼줘!" 하고 골라내는 색인 탭입니다.
    def by_type(self, entity_type: str) -> list[ExtractedEntity]:
        """Return entities matching a specific entity type."""
        return [e for e in self.entities if e.entity_type == entity_type]

    # [1차]: 5대 패턴별 요약 리스트(summary)와 상세 엔티티 목록(entities)을 딕셔너리로 직렬화합니다.
    # [2차]: 바인더 내용을 한눈에 보는 요약표와 상세 명세서로 출력합니다.
    def to_dict(self) -> dict[str, Any]:
        """Serialize extraction result to a dictionary."""
        grouped: dict[str, list[str]] = {
            "email": [],
            "phone": [],
            "date": [],
            "amount": [],
            "url": [],
        }
        for entity in self.entities:
            grouped.setdefault(entity.entity_type, []).append(entity.normalized)
        return {
            "text": self.text,
            "summary": grouped,
            "entities": [e.to_dict() for e in self.entities],
        }


# [1차]: 감성 사전에 매칭된 개별 토큰의 원형, 기본 점수, 규칙 적용 후 최종 점수를 기록합니다.
# [2차]: 채점관의 채점표에서 "어느 단어 때문에 몇 점이 붙었는지" 적어두는 영수증 한 줄입니다.
@dataclass(frozen=True)
class SentimentToken:
    """Matched sentiment-bearing token and rule adjustments."""

    surface: str
    matched_word: str
    base_score: float
    final_score: float
    rules_applied: tuple[str, ...] = ()

    # [1차]: 부동소수점 오차를 정리(round 4자리)하여 딕셔너리로 변환합니다.
    # [2차]: 소수점이 지저분하게 길어지지 않도록 깔끔히 반올림해 영수증을 인쇄합니다.
    def to_dict(self) -> dict[str, Any]:
        """Serialize token details."""
        return {
            "surface": self.surface,
            "matched_word": self.matched_word,
            "base_score": self.base_score,
            "final_score": round(self.final_score, 4),
            "rules_applied": list(self.rules_applied),
        }


# [1차]: 문장 전체의 감성 판정(positive/negative/neutral), 최종/원본 점수, 토큰 근거를 담습니다.
# [2차]: 문장 하나에 대한 감성 채점 성적표 전체입니다.
@dataclass
class SentimentResult:
    """Result of rule-based sentiment analysis."""

    text: str
    label: str
    score: float
    raw_score: float
    matched_tokens: list[SentimentToken] = field(default_factory=list)
    applied_rules: list[str] = field(default_factory=list)

    # [1차]: 감성 분석 결과를 JSON 호환 딕셔너리로 직렬화합니다.
    # [2차]: 성적표를 JSON 보고서 형식으로 깔끔하게 포장합니다.
    def to_dict(self) -> dict[str, Any]:
        """Serialize sentiment result."""
        return {
            "text": self.text,
            "label": self.label,
            "score": round(self.score, 4),
            "raw_score": round(self.raw_score, 4),
            "matched_tokens": [t.to_dict() for t in self.matched_tokens],
            "applied_rules": list(self.applied_rules),
        }


# [1차]: 정보 추출 결과와 감성 분석 결과를 결합한 통합 파이프라인 출력 모델입니다.
# [2차]: 스캐너 결과지와 감성 성적표를 한 폴더에 합쳐 담은 최종 결과물입니다.
@dataclass
class PipelineResult:
    """Combined information extraction and sentiment analysis output."""

    text: str
    extraction: ExtractionResult
    sentiment: SentimentResult

    # [1차]: 하위 extraction/sentiment 객체의 to_dict()를 재귀 호출해 통합 딕셔너리를 생성합니다.
    # [2차]: 두 결과지를 하나의 JSON 문서로 합본 인쇄합니다.
    def to_dict(self) -> dict[str, Any]:
        """Serialize combined pipeline result."""
        return {
            "text": self.text,
            "extraction": self.extraction.to_dict(),
            "sentiment": self.sentiment.to_dict(),
        }


# [1차]: 정보 추출 단일 패턴의 TP/FP/FN을 저장하고 Precision/Recall/F1을 동적 프로퍼티로 계산합니다.
# [2차]: "맞힌 개수·헛짚은 개수·놓친 개수"만 넣으면 정밀도·재현율·F1을 자동 계산해 주는 성적 계산기입니다.
@dataclass
class PatternMetrics:
    """Precision, Recall, and F1 metrics for a single IE pattern."""

    pattern: str
    tp: int
    fp: int
    fn: int

    # [1차]: 정밀도 = TP / (TP + FP), 분모 0 방어로 ZeroDivisionError를 차단합니다.
    # [2차]: "내가 정답이라고 뽑은 것 중 진짜 정답 비율"을 구합니다 (안 뽑았으면 0.0).
    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    # [1차]: 재현율 = TP / (TP + FN), 전체 실제 정답 대비 찾아낸 비율을 계산합니다.
    # [2차]: "숨어 있던 전체 보물 중 내가 실제로 찾아낸 비율"을 구합니다.
    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    # [1차]: 정밀도와 재현율의 조화평균(2*P*R / (P+R))으로 F1 점수를 산출합니다.
    # [2차]: 정밀도와 재현율 중 한쪽만 높고 한쪽이 낮으면 점수를 깎는 깐깐한 종합 점수입니다.
    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    # [1차]: 모든 지표와 카운트를 소수 4자리로 반올림해 딕셔너리로 반환합니다.
    # [2차]: 패턴별 채점 결과를 표에 넣기 좋게 정리해 돌려줍니다.
    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern": self.pattern,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


# [1차]: 감성 분류 실험 설정별 혼동행렬(TP/TN/FP/FN)과 중립 건수를 집계하는 모델입니다.
# [2차]: 감성 분석 모의고사 채점표(정확도·정밀도·재현율·F1·모르겠음 건수)를 담는 상자입니다.
@dataclass
class SentimentMetrics:
    """Classification metrics for sentiment analysis evaluation."""

    config_name: str
    total: int
    correct: int
    tp: int
    tn: int
    fp: int
    fn: int
    neutral_count: int = 0

    # [1차]: 전체 표본 대비 정분류 비율(Accuracy)을 계산합니다.
    # [2차]: 500문제 중 몇 문제를 맞혔는지 백분율 점수(정확도)를 구합니다.
    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    # [1차]: 긍정 예측 중 실제 긍정 비율(Precision)을 계산합니다.
    # [2차]: "긍정 리뷰!"라고 찍은 것 중 진짜 긍정인 비율입니다.
    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    # [1차]: 실제 긍정 중 긍정으로 맞힌 비율(Recall)을 계산합니다.
    # [2차]: 진짜 긍정 리뷰들 중 놓치지 않고 찾아낸 비율입니다.
    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    # [1차]: 정밀도와 재현율의 조화평균 F1을 계산합니다.
    # [2차]: 긍정 탐색의 정확성과 꼼꼼함을 하나로 묶은 종합 점수입니다.
    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    # [1차]: 모든 감성 평가 지표를 JSON 친화적 딕셔너리로 변환합니다.
    # [2차]: 실험 설정별 성적표를 리포트와 차트에 넘기기 좋게 출력합니다.
    def to_dict(self) -> dict[str, Any]:
        return {
            "config_name": self.config_name,
            "total": self.total,
            "correct": self.correct,
            "tp": self.tp,
            "tn": self.tn,
            "fp": self.fp,
            "fn": self.fn,
            "neutral_count": self.neutral_count,
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }
