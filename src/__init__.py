"""Rule-Based Information Extraction & Sentiment Analysis Package."""

# [1차]: evaluator 모듈에서 정보 추출 평가기와 감성 분석 평가기 클래스를 가져옵니다.
# [2차]: 시험 채점관 2명(정보 추출 담당, 감성 분석 담당)을 패키지 현관으로 불러옵니다.
from src.evaluator import InformationExtractionEvaluator, SentimentEvaluator

# [1차]: info_extractor 모듈에서 정규표현식 기반 정보 추출기 클래스를 가져옵니다.
# [2차]: 택배 송장에서 전화번호·이메일·금액을 쏙쏙 뽑아내는 자동 스캐너를 데려옵니다.
from src.info_extractor import InfoExtractor

# [1차]: models 모듈에서 입출력 및 평가 지표를 담는 데이터클래스 7종을 가져옵니다.
# [2차]: 데이터를 정갈하게 담아 나르는 표준 도시락 통 7세트를 준비합니다.
from src.models import (
    ExtractedEntity,
    ExtractionResult,
    PatternMetrics,
    PipelineResult,
    SentimentMetrics,
    SentimentResult,
    SentimentToken,
)

# [1차]: pipeline 모듈에서 정보 추출과 감성 분석을 결합한 통합 파이프라인 클래스를 가져옵니다.
# [2차]: 스캐너와 채점관을 한 줄로 연결한 자동화 컨베이어 벨트를 연결합니다.
from src.pipeline import RuleBasedNLPPipeline

# [1차]: sentiment_analyzer 모듈에서 규칙 기반 감성 분석기 클래스를 가져옵니다.
# [2차]: 부정어와 강조어까지 따져 점수를 매기는 감성 채점관을 데려옵니다.
from src.sentiment_analyzer import SentimentAnalyzer

# [1차]: sentiment_lexicon 모듈에서 감성 사전 로더 클래스를 가져옵니다.
# [2차]: 단어별 호감도 점수가 적힌 두꺼운 사전 책자를 가져옵니다.
from src.sentiment_lexicon import SentimentLexicon

# [1차]: `from src import *` 실행 시 외부에 공개할 심볼 목록을 명시적으로 정의합니다.
# [2차]: 가게 진열대에 손님들이 바로 꺼내 쓸 수 있는 공식 대표 상품 목록표를 붙입니다.
__all__ = [
    "ExtractedEntity",
    "ExtractionResult",
    "InfoExtractor",
    "InformationExtractionEvaluator",
    "PatternMetrics",
    "PipelineResult",
    "RuleBasedNLPPipeline",
    "SentimentAnalyzer",
    "SentimentEvaluator",
    "SentimentLexicon",
    "SentimentMetrics",
    "SentimentResult",
    "SentimentToken",
]
