"""Sentiment lexicon loader combining KNU SentiLex and custom domain words."""

# [1차]: 최신 타입 어노테이션 문법을 안전하게 평가하도록 지연 평가를 활성화합니다.
# [2차]: 설계도의 타입 이름표를 유연하게 읽도록 호환 옵션을 켭니다.
from __future__ import annotations

# [1차]: KNU 감성사전 및 도메인 사전 JSON 파일을 파싱하기 위해 json 모듈을 가져옵니다.
# [2차]: JSON 형식으로 적힌 단어 점수표를 파이썬 딕셔너리로 읽어들이는 해독기를 가져옵니다.
import json

# [1차]: 이중부정 패턴을 정규표현식 객체로 컴파일하기 위해 re 모듈을 가져옵니다.
# [2차]: '나쁘지 않' 같은 이중부정 문구 탐지기를 만들기 위해 패턴 도구를 가져옵니다.
import re

# [1차]: OS 독립적 경로 연산을 위해 pathlib.Path를 가져옵니다.
# [2차]: 윈도우(\)와 맥(/) 경로 차이 없이 파일 주소를 안전하게 다루는 지도를 가져옵니다.
from pathlib import Path

# [1차]: JSON 파싱 결과의 동적 타입을 표기하기 위해 Any를 가져옵니다.
# [2차]: 어떤 값이든 담길 수 있음을 표시하는 범용 라벨을 가져옵니다.
from typing import Any

# [1차]: 현재 파일 위치(__file__) 기준 상위 2단계 폴더의 data/ 디렉터리 경로를 계산합니다.
# [2차]: 어느 폴더에서 프로그램을 실행하든 항상 프로젝트 안의 data/ 창고를 정확히 찾아갑니다.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# [1차]: KNU 한국어 감성사전과 커스텀 도메인 사전·부정어·강조어·이중부정 규칙을 통합 관리하는 클래스입니다.
# [2차]: 전국 공통 단어 점수표(KNU)와 우리 도메인 전용 메뉴판(60개)을 한 권의 사전으로 합본하는 사서입니다.
class SentimentLexicon:
    """Loads KNU Korean Sentiment Lexicon and merges custom domain rules.

    External Lexicon Attribution:
        KNU Korean Sentiment Lexicon (KnuSentiLex)
        Department of Software Convergence, Kunsan National University
        https://github.com/park1200656/KnuSentiLex
    """

    # [1차]: KNU/도메인 사전 파일 경로를 선택 인자로 받아 초기화하고 즉시 메모리에 적재합니다.
    # [2차]: 사전 책자 위치를 전달받으면(안 주면 기본 data/ 폴더) 책장을 열어 단어들을 머릿속에 외웁니다.
    def __init__(
        self,
        knu_path: Path | None = None,
        domain_path: Path | None = None,
    ) -> None:
        # [1차]: 인자가 None이면 기본 SentiWord_info.json 및 domain_lexicon.json 경로를 사용합니다.
        # [2차]: 별도 사전 파일을 안 주면 프로젝트 기본 창고의 사전 2권을 자동으로 집어 듭니다.
        self.knu_path = knu_path or (DEFAULT_DATA_DIR / "SentiWord_info.json")
        self.domain_path = domain_path or (DEFAULT_DATA_DIR / "domain_lexicon.json")

        # [1차]: O(1) 조회용 단어-점수 해시맵과 도메인 단어·부정어·강조어·이중부정 컨테이너를 초기화합니다.
        # [2차]: 단어 점수 색인표, 부정어 목록, 강조어 배율표, 이중부정 탐지기 보관함을 비워 준비합니다.
        self.word_scores: dict[str, float] = {}
        self.domain_words: dict[str, float] = {}
        self.knu_count: int = 0
        self.pre_negators: set[str] = set()
        self.post_negators: set[str] = set()
        self.intensifiers: dict[str, float] = {}
        self.diminishers: dict[str, float] = {}
        self.double_negation_patterns: list[tuple[re.Pattern[str], float, str]] = []
        self.contrast_conjunctions: set[str] = set()

        # [1차]: KNU 외부 사전을 먼저 적재한 뒤 도메인 사전으로 덮어써 도메인 우선순위를 보장합니다.
        # [2차]: 공통 백과사전을 먼저 펼치고, 우리 가게 전용 메뉴판을 위에 덮어써 최신 기준을 우선합니다.
        self._load_knu_lexicon()
        self._load_domain_lexicon()

    # [1차]: KNU SentiWord_info.json을 UTF-8로 읽어 극성 0이 아닌 어휘와 어근(2자 이상)을 적재합니다.
    # [2차]: 군산대 감성사전에서 긍정/부정 점수가 있는 단어와 핵심 뿌리(어근)를 색인표에 옮겨 적습니다.
    def _load_knu_lexicon(self) -> None:
        """Load KNU SentiWord_info.json entries into word_scores."""
        # [1차]: 파일이 존재하지 않으면 예외를 발생시키지 않고 조용히 반환합니다.
        # [2차]: 책이 책장에 없으면 에러를 내며 멈추지 않고 다음 단계로 넘어갑니다.
        if not self.knu_path.exists():
            return
        # [1차]: JSON 배열을 파싱하여 각 단어 엔트리 딕셔너리 리스트를 얻습니다.
        # [2차]: JSON 파일 전체를 파이썬 리스트로 펼쳐 읽습니다.
        raw_entries: list[dict[str, Any]] = json.loads(
            self.knu_path.read_text(encoding="utf-8")
        )
        # [1차]: 모든 엔트리를 순회하며 word, word_root, polarity를 추출합니다.
        # [2차]: 사전 항목을 한 줄씩 읽으며 단어와 감성 점수를 확인합니다.
        for entry in raw_entries:
            word = str(entry.get("word", "")).strip()
            root = str(entry.get("word_root", "")).strip()
            # [1차]: polarity 문자열을 float로 변환하며 형식이 깨진 항목은 안전하게 건너뜁니다.
            # [2차]: 점수 칸에 숫자가 아닌 엉뚱한 글자가 적혀 있으면 건너뜁니다.
            try:
                polarity = float(entry.get("polarity", 0))
            except (TypeError, ValueError):
                continue
            # [1차]: 중립(0.0) 단어는 점수 합산에 영향이 없으므로 사전에 저장하지 않습니다.
            # [2차]: 감정이 없는 0점짜리 단어는 사전 부피만 늘리므로 생략합니다.
            if polarity == 0.0:
                continue
            # [1차]: 표제어(word)를 사전에 등록하고 적재 카운트를 증가시킵니다.
            # [2차]: 유효한 감성 단어를 색인표에 기록하고 카운터를 1 올립니다.
            if word:
                self.word_scores[word] = polarity
                self.knu_count += 1
            # [1차]: 2글자 이상 어근(word_root)이 미등록 상태이면 보조 키로 추가해 활용형 매칭률을 높입니다.
            # [2차]: '훌륭하다'의 뿌리 '훌륭'도 같이 적어두어 '훌륭해요' 같은 변형도 잘 찾게 합니다.
            if root and len(root) >= 2 and root not in self.word_scores:
                self.word_scores[root] = polarity

    # [1차]: domain_lexicon.json에서 도메인 특화 어휘, 전/후위 부정어, 강조/약화어, 이중부정 패턴을 적재합니다.
    # [2차]: 영화 리뷰·고객 문의 전용 신조어 60개와 부정어·강조어 규칙표를 읽어와 장착합니다.
    def _load_domain_lexicon(self) -> None:
        """Load domain-specific words and negation/intensifier rule tables."""
        # [1차]: 도메인 사전 파일이 없으면 안전하게 종료합니다.
        # [2차]: 전용 메뉴판 파일이 없으면 빈 상태로 넘어갑니다.
        if not self.domain_path.exists():
            return
        # [1차]: JSON 파일을 UTF-8로 읽어 딕셔너리로 파싱합니다.
        # [2차]: 전용 메뉴판 파일을 펼쳐 내용을 읽습니다.
        data: dict[str, Any] = json.loads(
            self.domain_path.read_text(encoding="utf-8")
        )
        # [1차]: 도메인 단어를 domain_words와 통합 word_scores 양쪽에 등록(기존 KNU 점수 덮어쓰기)합니다.
        # [2차]: '갓작', '노잼', '오배송' 같은 전용 단어를 점수표에 우선 반영합니다.
        for word, score in data.get("domain_words", {}).items():
            val = float(score)
            self.domain_words[word] = val
            self.word_scores[word] = val

        # [1차]: 전위/후위 부정어와 역접 접속사는 O(1) 멤버십 검사를 위해 set으로 변환합니다.
        # [2차]: '안', '못', '않다', '하지만' 목록을 초고속 검색용 주머니(set)에 담습니다.
        self.pre_negators = set(data.get("pre_negators", []))
        self.post_negators = set(data.get("post_negators", []))
        self.intensifiers = {
            k: float(v) for k, v in data.get("intensifiers", {}).items()
        }
        self.diminishers = {
            k: float(v) for k, v in data.get("diminishers", {}).items()
        }
        self.contrast_conjunctions = set(data.get("contrast_conjunctions", []))

        # [1차]: 이중부정 정규식 문자열들을 미리 re.compile()해 튜플 리스트로 보관합니다.
        # [2차]: '나쁘지 않', '지루하지 않' 같은 이중부정 탐지기를 미리 조립해 둡니다.
        self.double_negation_patterns = []
        for item in data.get("double_negation_patterns", []):
            compiled = re.compile(item["pattern"])
            self.double_negation_patterns.append(
                (compiled, float(item["score"]), str(item["label"]))
            )

    # [1차]: 통합 감성 사전에 등록된 고유 키 총 개수를 반환하는 프로퍼티입니다.
    # [2차]: 사전에 총 몇 개의 단어가 들어있는지 알려주는 카운터입니다.
    @property
    def total_words(self) -> int:
        """Return total number of unique sentiment entries."""
        return len(self.word_scores)

    # [1차]: 직접 추가한 도메인 특화 단어 개수를 반환하는 프로퍼티입니다.
    # [2차]: 우리가 직접 추가한 도메인 전용 단어가 몇 개인지(60개) 확인해 줍니다.
    @property
    def domain_word_count(self) -> int:
        """Return number of custom domain-specific sentiment entries."""
        return len(self.domain_words)

    # [1차]: 토큰을 직접 조회 → 한국어 어미/조사 제거 후 어간+'다'/'하다' 조회 → 최장 접두사 매칭 순으로 탐색합니다.
    # [2차]: '좋았습니다'처럼 꼬리가 붙은 한국어 단어에서 꼬리를 떼어내 사전 속 원형('좋다')을 찾아내는 탐색기입니다.
    def lookup(self, token: str) -> tuple[str, float] | None:
        """Look up a token directly or via basic Korean stem/particle stripping."""
        # [1차]: 빈 문자열 입력 시 즉시 None을 반환합니다.
        # [2차]: 빈칸이 들어오면 사전을 뒤지지 않고 바로 "없음(None)"을 돌려줍니다.
        if not token:
            return None
        # [1차]: 원형 그대로 사전에 존재하면 즉시 (토큰, 점수)를 반환합니다.
        # [2차]: 단어 그대로 사전에 있으면 1초도 안 걸려 바로 점수를 찾습니다.
        if token in self.word_scores:
            return token, self.word_scores[token]

        # [1차]: 긴 어미/조사부터 순차적으로 꼬리를 제거하며 어간·기본형('다'/'하다')을 사전에 대조합니다.
        # [2차]: '만족스럽습니다'에서 '습니다' 꼬리를 떼어내고 '다'를 붙여 '만족스럽다'를 찾아냅니다.
        for suffix in (
            "습니다", "입니다", "이에요", "예요", "했어요", "합니다",
            "네요", "어요", "아요", "해요", "군요", "지만", "는데",
            "하고", "해서", "하게", "하니", "하다", "했다", "였다",
            "었다", "았다", "이다", "으로", "에서", "까지",
            "부터", "보다", "처럼", "만큼", "은", "는", "이", "가",
            "을", "를", "에", "의", "도", "만", "과", "와", "로",
            "요", "다", "고", "게", "지", "네", "아", "어", "음", "함", "됨",
        ):
            # [1차]: 어간이 최소 1글자 이상 남을 때만 접미사를 제거합니다 ('좋지' -> '좋'+'다'='좋다' 지원).
            # [2차]: 꼬리를 떼어냈을 때 몸통이 최소 1글자는 남아 있어야 진짜 단어로 인정합니다.
            if len(token) > len(suffix) and token.endswith(suffix):
                stem = token[: -len(suffix)]
                # [1차]: 1글자 오탐을 막기 위해 bare 어간 매칭은 2글자 이상일 때만 허용합니다.
                # [2차]: 2글자 이상 몸통('최고', '실망')이 사전에 있으면 바로 점수를 반환합니다.
                if len(stem) >= 2 and stem in self.word_scores:
                    return stem, self.word_scores[stem]
                # [1차]: 형용사/동사 기본형 복원(stem + '다')을 사전에 조회합니다 ('좋지' -> '좋다').
                # [2차]: 몸통 뒤에 '다'를 붙여 사전 기본형('좋다', '싫다')이 있는지 확인합니다.
                if (stem + "다") in self.word_scores:
                    return stem + "다", self.word_scores[stem + "다"]
                # [1차]: 명사+하다 파생형(stem + '하다')을 사전에 조회합니다.
                # [2차]: 몸통 뒤에 '하다'를 붙여 '만족하다', '지루하다' 형태가 있는지 확인합니다.
                if len(stem) >= 2 and (stem + "하다") in self.word_scores:
                    return stem + "하다", self.word_scores[stem + "하다"]

        # [1차]: 교착어 특성상 복합 어미가 붙은 경우 최대 8자에서 2자까지 최장 접두사 매칭을 시도합니다.
        # [2차]: '재미있었거든요'처럼 꼬리가 길게 붙었으면 앞머리부터 가장 길게 겹치는 단어를 찾아냅니다.
        max_len = min(len(token), 8)
        for length in range(max_len, 1, -1):
            prefix = token[:length]
            if prefix in self.word_scores:
                return prefix, self.word_scores[prefix]
            if (prefix + "다") in self.word_scores:
                return prefix + "다", self.word_scores[prefix + "다"]

        # [1차]: 모든 탐색에 실패하면 사전에 없는 단어(OOV)로 간주해 None을 반환합니다.
        # [2차]: 사전을 다 뒤져도 못 찾으면 "모르는 단어(None)"라고 솔직하게 답합니다.
        return None
