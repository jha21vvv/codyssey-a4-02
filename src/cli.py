"""Command-line interface for Rule-Based IE & Sentiment Analysis Pipeline."""

# [1차]: 지연된 타입 어노테이션 평가를 활성화합니다.
# [2차]: 파이썬이 최신 타입 표기를 부드럽게 읽도록 호환 스위치를 켭니다.
from __future__ import annotations

# [1차]: 터미널 인자(서브커맨드 및 입력 텍스트)를 파싱하기 위해 표준 argparse 모듈을 가져옵니다.
# [2차]: 사용자가 터미널에 친 명령어를 해석해 주는 접수원 모듈을 불러옵니다.
import argparse

# [1차]: 분석 결과를 보기 좋은 UTF-8 JSON 문자열로 직렬화하기 위해 json 모듈을 가져옵니다.
# [2차]: 파이썬 딕셔너리를 깔끔한 JSON 보고서 양식으로 인쇄해 주는 프린터를 가져옵니다.
import json

# [1차]: 표준 출력 스트림(sys.stdout) 인코딩 제어 및 종료 코드 반환을 위해 sys를 가져옵니다.
# [2차]: 터미널 화면과 운영체제를 연결하는 배관 모듈을 가져옵니다.
import sys

# [1차]: 정량 평가기(IE/감성) 클래스를 가져옵니다.
# [2차]: 전체 성적표를 채점해 주는 평가관들을 불러옵니다.
from src.evaluator import InformationExtractionEvaluator, SentimentEvaluator

# [1차]: 정규표현식 정보 추출기 클래스를 가져옵니다.
# [2차]: 정보 추출 스캐너를 가져옵니다.
from src.info_extractor import InfoExtractor

# [1차]: 통합 NLP 파이프라인 클래스를 가져옵니다.
# [2차]: 정보 추출+감성 분석 통합 작업대를 가져옵니다.
from src.pipeline import RuleBasedNLPPipeline

# [1차]: 규칙 기반 감성 분석기 클래스를 가져옵니다.
# [2차]: 감성 채점관을 가져옵니다.
from src.sentiment_analyzer import SentimentAnalyzer


# [1차]: Windows CP949 콘솔 환경에서 한글 출력이 깨지지 않도록 stdout을 UTF-8로 재설정합니다.
# [2차]: 윈도우 터미널이 한글을 외계어로 출력하지 않도록 통역기를 UTF-8 모드로 고정합니다.
def _configure_utf8_stdout() -> None:
    """Ensure UTF-8 output on Windows consoles to prevent Korean garbling."""
    # [1차]: sys.stdout 객체에 reconfigure 메서드가 존재하는지 안전하게 확인합니다.
    # [2차]: 출력 창구에 언어 변경 버튼이 있는지 먼저 확인하고 누릅니다.
    if hasattr(sys.stdout, "reconfigure"):
        # [1차]: 표준 출력 인코딩을 utf-8로 강제 변경합니다.
        # [2차]: 화면 출력 언어를 전 세계 공용 UTF-8로 맞춥니다.
        sys.stdout.reconfigure(encoding="utf-8")


# [1차]: extract / sentiment / pipeline / evaluate 4개 서브커맨드를 정의한 파서를 생성합니다.
# [2차]: 키오스크 화면에 4개 메뉴 버튼(추출/감성/통합/평가)을 배치하는 함수입니다.
def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    # [1차]: 프로그램 이름과 설명이 포함된 최상위 ArgumentParser를 초기화합니다.
    # [2차]: 키오스크 메인 간판을 달고 접수 창구를 엽니다.
    parser = argparse.ArgumentParser(
        prog="rule-nlp",
        description="규칙 기반 정보 추출 및 감성 분석 파이프라인 CLI",
    )
    # [1차]: 필수 서브커맨드 그룹을 추가하고 선택된 명령어를 args.command에 저장합니다.
    # [2차]: 손님이 4개 메뉴 중 하나를 반드시 누르도록 버튼 묶음을 만듭니다.
    sub = parser.add_subparsers(dest="command", required=True)

    # [1차]: 정보 추출 전용 서브커맨드 `extract`와 필수 위치 인자 `text`를 등록합니다.
    # [2차]: "1번 버튼: 정보 추출"과 문장 입력 칸을 만듭니다.
    p_ext = sub.add_parser("extract", help="정규표현식 기반 5대 패턴 정보 추출")
    p_ext.add_argument("text", help="분석할 입력 문장")

    # [1차]: 감성 분석 전용 서브커맨드 `sentiment`와 필수 위치 인자 `text`를 등록합니다.
    # [2차]: "2번 버튼: 감성 분석"과 문장 입력 칸을 만듭니다.
    p_sent = sub.add_parser("sentiment", help="감성 사전 기반 감성 분석")
    p_sent.add_argument("text", help="분석할 입력 문장")

    # [1차]: 통합 파이프라인 서브커맨드 `pipeline`과 필수 위치 인자 `text`를 등록합니다.
    # [2차]: "3번 버튼: 정보+감성 한꺼번에 분석"과 문장 입력 칸을 만듭니다.
    p_pipe = sub.add_parser("pipeline", help="정보 추출 + 감성 분석 통합 실행")
    p_pipe.add_argument("text", help="분석할 입력 문장")

    # [1차]: 전체 데이터셋 정량 평가 서브커맨드 `evaluate`를 등록합니다.
    # [2차]: "4번 버튼: 모의고사 560문제 전체 채점" 버튼을 만듭니다.
    sub.add_parser("evaluate", help="IE(60문장) 및 NSMC(500건) 정량 평가 실행")
    # [1차]: 완성된 파서 객체를 반환합니다.
    # [2차]: 조립이 끝난 키오스크 접수대를 돌려줍니다.
    return parser


# [1차]: CLI 진입점으로 인자 파싱 → 해당 엔진 실행 → JSON 출력 → 종료 코드 반환을 수행합니다.
# [2차]: 사용자가 터미널에서 엔터를 누르면 주문을 받아 요리하고 접시에 담아 내보내는 메인 함수입니다.
def main(argv: list[str] | None = None) -> int:
    """Run CLI command and print JSON output."""
    # [1차]: 한글 깨짐 방지를 위해 UTF-8 표준 출력을 먼저 활성화합니다.
    # [2차]: 음식을 내보내기 전에 한글이 안 깨지도록 화면 설정부터 맞춥니다.
    _configure_utf8_stdout()
    # [1차]: 인자 파서를 생성하고 argv(테스트 주입 또는 sys.argv)를 파싱합니다.
    # [2차]: 키오스크에서 사용자가 누른 버튼과 입력 문장을 읽어옵니다.
    parser = build_parser()
    args = parser.parse_args(argv)

    # [1차]: 선택된 서브커맨드에 따라 적절한 모듈을 호출하고 딕셔너리 결과를 얻습니다.
    # [2차]: 누른 메뉴에 맞는 주방 코너로 주문을 넘깁니다.
    if args.command == "extract":
        output = InfoExtractor().extract_all(args.text).to_dict()
    elif args.command == "sentiment":
        output = SentimentAnalyzer().analyze(args.text).to_dict()
    elif args.command == "pipeline":
        output = RuleBasedNLPPipeline().process(args.text).to_dict()
    elif args.command == "evaluate":
        output = {
            "information_extraction": InformationExtractionEvaluator().evaluate_dataset(),
            "sentiment_analysis": SentimentEvaluator().evaluate_ablation(),
        }
    else:
        # [1차]: 예상치 못한 명령어 분기 시 도움말을 출력하고 오류 코드 1을 반환합니다.
        # [2차]: 메뉴판에 없는 주문이면 안내판을 보여주고 실패 신호(1)를 보냅니다.
        parser.print_help()
        return 1

    # [1차]: ensure_ascii=False로 한글을 유니코드 이스케이프 없이 그대로 들여쓰기 JSON 출력합니다.
    # [2차]: 완성된 결과를 한글이 예쁘게 보이는 JSON 표로 화면에 인쇄합니다.
    print(json.dumps(output, ensure_ascii=False, indent=2))
    # [1차]: 정상 종료 코드 0을 반환합니다.
    # [2차]: "작업 완벽 완료!" 도장(0)을 찍고 종료합니다.
    return 0


# [1차]: 스크립트가 직접 실행(`python -m src.cli`)될 때만 main()을 호출하고 종료 코드를 전달합니다.
# [2차]: 다른 코드가 부품으로 빌려갈 때는 조용히 있고, 직접 켰을 때만 스위치를 올립니다.
if __name__ == "__main__":
    raise SystemExit(main())
