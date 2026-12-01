"""Integrated Rule-Based NLP Pipeline combining IE and Sentiment Analysis."""

# [1차]: 파이썬 타입 힌트 문자열 평가를 지연시켜 최신 타입 문법(`X | Y`) 호환성을 보장합니다.
# [2차]: 설계도에 아직 안 그린 부품 이름을 먼저 적어두어도 에러가 나지 않게 예약표를 겁니다.
from __future__ import annotations

# [1차]: 반복 가능한 객체(리스트, 제너레이터 등)를 타입 힌트로 표현하기 위해 Iterable을 가져옵니다.
# [2차]: "여러 문장이 줄 서서 들어오는 바구니"를 표현하는 이름표를 가져옵니다.
from typing import Iterable

# [1차]: 정규표현식 기반 정보 추출기 클래스를 임포트합니다.
# [2차]: 텍스트에서 연락처·날짜·금액을 뽑아내는 스캐너 부품을 가져옵니다.
from src.info_extractor import InfoExtractor

# [1차]: 통합 파이프라인 결과를 담는 PipelineResult 데이터클래스를 임포트합니다.
# [2차]: 정보 추출 결과와 감성 분석 결과를 한 상자에 포장하는 통합 포장지를 가져옵니다.
from src.models import PipelineResult

# [1차]: 감성 사전 기반 감성 분석기 클래스를 임포트합니다.
# [2차]: 문장의 긍정/부정 기분을 점수화하는 채점관 부품을 가져옵니다.
from src.sentiment_analyzer import SentimentAnalyzer


# [1차]: 정보 추출기와 감성 분석기를 합성(Composition)하여 단일 인터페이스로 실행하는 클래스입니다.
# [2차]: 택배 스캐너(정보 추출)와 고객 만족도 판독기(감성 분석)를 한 라인에 묶은 통합 작업대입니다.
class RuleBasedNLPPipeline:
    """End-to-end pipeline for customer inquiry and review analysis."""

    # [1차]: 외부에서 extractor/analyzer를 주입(DI)받거나, 미지정 시 기본 인스턴스를 생성합니다.
    # [2차]: 테스트용 장난감 부품을 끼울 수도 있고, 안 주면 정품 부품을 자동 장착합니다.
    def __init__(
        self,
        extractor: InfoExtractor | None = None,
        analyzer: SentimentAnalyzer | None = None,
    ) -> None:
        # [1차]: 전달된 extractor가 없으면 기본 InfoExtractor()를 할당합니다.
        # [2차]: 스캐너를 따로 안 가져왔으면 창고에서 기본 스캐너를 꺼내 설치합니다.
        self.extractor = extractor or InfoExtractor()
        # [1차]: 전달된 analyzer가 없으면 기본 SentimentAnalyzer()를 할당합니다.
        # [2차]: 채점관을 따로 안 가져왔으면 기본 채점관을 옆자리에 앉힙니다.
        self.analyzer = analyzer or SentimentAnalyzer()

    # [1차]: 단일 텍스트에 대해 정보 추출과 감성 분석을 순차 수행해 PipelineResult로 반환합니다.
    # [2차]: 고객 문의 1건이 들어오면 정보 뽑기와 기분 판정을 한 번에 끝내서 보고서로 돌려줍니다.
    def process(self, text: str | None) -> PipelineResult:
        """Run both information extraction and sentiment analysis on text."""
        # [1차]: 입력이 None인 경우에도 예외 없이 처리되도록 빈 문자열로 방어 정규화합니다.
        # [2차]: 빈 종이(None)가 들어와도 기계가 멈추지 않게 백지("")로 바꿔 끼웁니다.
        safe_text = text or ""
        # [1차]: 정규표현식 정보 추출 엔진을 실행하여 5대 패턴 엔티티를 추출합니다.
        # [2차]: 1번 작업대에서 이메일·전화번호·날짜·금액·URL을 쏙쏙 뽑아냅니다.
        extraction = self.extractor.extract_all(safe_text)
        # [1차]: 감성 분석 엔진을 실행하여 감성 점수·라벨·적용 규칙을 계산합니다.
        # [2차]: 2번 작업대에서 이 고객이 화났는지 만족했는지 점수를 매깁니다.
        sentiment = self.analyzer.analyze(safe_text)
        # [1차]: 원문, 추출 결과, 감성 결과를 하나의 PipelineResult 객체로 묶어 반환합니다.
        # [2차]: 두 작업대의 결과물을 한 봉투에 담아 최종 출고합니다.
        return PipelineResult(
            text=safe_text,
            extraction=extraction,
            sentiment=sentiment,
        )

    # [1차]: 여러 문장이 담긴 이터러블을 순회하며 process()를 일괄 적용한 리스트를 반환합니다.
    # [2차]: 고객 문의 100통이 담긴 우편 자루를 컨베이어 벨트에 한꺼번에 올려 처리합니다.
    def process_batch(self, texts: Iterable[str]) -> list[PipelineResult]:
        """Process multiple texts sequentially."""
        # [1차]: 리스트 컴프리헨션으로 각 텍스트에 process()를 호출해 결과 목록을 생성합니다.
        # [2차]: 한 통씩 처리한 보고서를 순서대로 파일철에 끼워 돌려줍니다.
        return [self.process(t) for t in texts]
