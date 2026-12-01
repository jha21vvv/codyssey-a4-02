"""Rule-based Sentiment Analysis module with negation, intensifiers, and double negation."""

# [1차]: 최신 타입 어노테이션 지연 평가를 활성화합니다.
# [2차]: 타입 힌트 이름표를 안전하게 읽도록 호환 옵션을 켭니다.
from __future__ import annotations

# [1차]: 토큰 분리용 정규표현식을 정의하기 위해 표준 re 모듈을 가져옵니다.
# [2차]: 문장을 단어 조각으로 깔끔하게 자르는 가위(re)를 가져옵니다.
import re

# [1차]: 감성 분석 최종 결과와 토큰별 채점 근거 데이터클래스를 가져옵니다.
# [2차]: 최종 성적표와 단어별 채점 영수증 양식을 가져옵니다.
from src.models import SentimentResult, SentimentToken

# [1차]: KNU+도메인 감성사전 로더 클래스를 가져옵니다.
# [2차]: 단어 점수표와 부정어·강조어 규칙 책자를 가져옵니다.
from src.sentiment_lexicon import SentimentLexicon


# [1차]: 감성 사전 점수 합산에 부정어·강조어·이중부정·역접 접속사 규칙을 결합하는 분석기 클래스입니다.
# [2차]: 단어 점수만 더하지 않고 "매우", "않다", "나쁘지 않다", "하지만"까지 따져 채점하는 깐깐한 채점관입니다.
class SentimentAnalyzer:
    """Computes sentence sentiment using a lexicon plus explicit linguistic rules."""

    # [1차]: 한글/영숫자 단어와 인터넷 감정 표현(ㅋㅋ, ㅠㅠ, ㅜㅜ, ^^)을 분리하는 토크나이저 정규식입니다.
    # [2차]: 문장에서 의미 있는 단어들과 'ㅋㅋ', 'ㅠㅠ', '^^' 같은 감정 기호만 쏙쏙 잘라내는 칼날입니다.
    TOKEN_PATTERN = re.compile(r"[가-힣A-Za-z0-9]+|[ㅋㅎㅠㅜ]{2,}|\^\^")

    # [1차]: 규칙별 on/off 플래그를 받아 Ablation(규칙 전후 비교) 실험이 가능하도록 초기화합니다.
    # [2차]: 부정어·강조어·이중부정 스위치를 각각 껐다 켤 수 있는 실험용 조종판을 세팅합니다.
    def __init__(
        self,
        lexicon: SentimentLexicon | None = None,
        use_negation: bool = True,
        use_intensifier: bool = True,
        use_double_negation: bool = True,
        use_contrast: bool = True,
        threshold: float = 0.0,
    ) -> None:
        self.lexicon = lexicon or SentimentLexicon()
        self.use_negation = use_negation
        self.use_intensifier = use_intensifier
        self.use_double_negation = use_double_negation
        self.use_contrast = use_contrast
        self.threshold = threshold

    # [1차]: TOKEN_PATTERN.findall()로 입력 문장을 토큰 리스트로 분할합니다.
    # [2차]: 문장을 단어 블록 리스트로 썰어 담습니다.
    def tokenize(self, text: str) -> list[str]:
        """Split Korean/English text into clean tokens."""
        return self.TOKEN_PATTERN.findall(text)

    # [1차]: 토큰이 후위 부정어('않다', '없다', '아니다', '못하다' 등)와 일치하거나 접두 일치하는지 판별합니다.
    # [2차]: '않았습니다', '없네요'처럼 뒤에 붙어 앞말을 뒤집는 부정어인지 확인합니다.
    def _is_post_negator(self, token: str) -> bool:
        """Check whether a token starts with or equals a Korean post-negator."""
        if token in self.lexicon.post_negators:
            return True
        return any(token.startswith(neg) for neg in self.lexicon.post_negators)

    # [1차]: 토큰이 강조어(×1.5 등) 또는 약화어(×0.6 등)인지 조회해 (배율, 규칙명)을 반환합니다.
    # [2차]: '매우'는 볼륨을 1.5배 키우고, '조금'은 볼륨을 0.6배 줄이는 볼륨 조절기를 확인합니다.
    def _get_modifier_weight(self, token: str) -> tuple[float, str] | None:
        """Return (multiplier, rule_label) if token is an intensifier or diminisher."""
        if token in self.lexicon.intensifiers:
            return self.lexicon.intensifiers[token], f"강조어({token})"
        if token in self.lexicon.diminishers:
            return self.lexicon.diminishers[token], f"약화어({token})"
        return None

    # [1차]: 단일 텍스트에 대해 이중부정 선탐지 → 토큰화 → 바이그램/유니그램 조회 → 규칙 적용 → 최종 판정을 수행합니다.
    # [2차]: 문장 1개가 들어오면 4단계 채점 절차를 거쳐 긍정/부정/중립 판정과 근거 영수증을 만들어 줍니다.
    def analyze(self, text: str | None) -> SentimentResult:
        """Analyze sentiment of a single text and return detailed score breakdown."""
        # [1차]: None 또는 공백 전용 문자열 입력 시 예외 없이 neutral(0.0) 결과를 반환합니다.
        # [2차]: 빈 종이가 들어오면 에러를 내지 않고 조용히 "중립(0점)"으로 처리합니다.
        if not text or not text.strip():
            return SentimentResult(
                text=text or "",
                label="neutral",
                score=0.0,
                raw_score=0.0,
                matched_tokens=[],
                applied_rules=[],
            )

        # [1차]: 앞뒤 공백을 제거한 작업 문자열과 점수 누적 변수들을 초기화합니다.
        # [2차]: 채점용 임시 메모지와 점수 계산기를 0으로 초기화합니다.
        working_text = text.strip()
        matched_tokens: list[SentimentToken] = []
        applied_rules: list[str] = []
        total_score = 0.0
        raw_total = 0.0

        # [1차]: 1단계 — 이중부정 단일 패턴('나쁘지 않', '지루하지 않')을 토큰 루프 전에 선탐지하고 공백으로 마스킹합니다.
        # [2차]: "나쁘지 않다"를 단순 뒤집기(+2점)로 과대평가하지 않게, 먼저 찾아내 약한 긍정(+0.8점) 도장을 찍고 지워둡니다.
        if self.use_double_negation:
            for pattern, dn_score, dn_label in self.lexicon.double_negation_patterns:
                for match in pattern.finditer(working_text):
                    surface = match.group(0)
                    matched_tokens.append(
                        SentimentToken(
                            surface=surface,
                            matched_word=surface,
                            base_score=-1.0,
                            final_score=dn_score,
                            rules_applied=(dn_label,),
                        )
                    )
                    applied_rules.append(dn_label)
                    total_score += dn_score
                    raw_total += -1.0
                working_text = pattern.sub(" ", working_text)

        # [1차]: 이중부정 구간이 제거된 문자열을 토큰 리스트로 분할합니다.
        # [2차]: 남은 문장을 단어 블록으로 잘라 줄 세웁니다.
        tokens = self.tokenize(working_text)

        # [1차]: 역접 접속사('하지만', '그러나', '근데')의 마지막 등장 위치를 찾아 후절 강조 기준점으로 삼습니다.
        # [2차]: 한국어는 "하지만" 뒤에 진짜 본심이 나오므로, "하지만"의 위치를 미리 책갈피로 꽂아둡니다.
        contrast_idx = -1
        if self.use_contrast:
            for idx, tok in enumerate(tokens):
                if tok in self.lexicon.contrast_conjunctions:
                    contrast_idx = idx

        # [1차]: 2단계 — 인덱스 i로 토큰을 선형 순회하며 감성 단어 탐색 및 수식 규칙을 적용합니다.
        # [2차]: 첫 번째 단어부터 마지막 단어까지 한 칸씩 걸어가며 채점을 시작합니다.
        i = 0
        while i < len(tokens):
            tok = tokens[i]

            # [1차]: 단독 부정어·강조어·약화어·역접 접속사는 감성 대상이 아닌 수식어이므로 직접 채점에서 건너뜁니다.
            # [2차]: '매우', '안', '않다' 같은 조미료 단어는 혼자 점수를 먹지 않고, 진짜 감성 단어를 꾸며줄 때만 씁니다.
            if (
                tok in self.lexicon.pre_negators
                or tok in self.lexicon.intensifiers
                or tok in self.lexicon.diminishers
                or tok in self.lexicon.contrast_conjunctions
                or self._is_post_negator(tok)
            ):
                i += 1
                continue

            # [1차]: 인접 2단어(Bigram)가 사전에 등록되어 있는지 우선 조회합니다 ('재미 있다', '시간 낭비' 등).
            # [2차]: 두 단어가 합쳐져 특별한 뜻이 되는 숙어가 사전에 있는지 먼저 2칸짜리 돋보기로 확인합니다.
            bigram_hit = None
            if i + 1 < len(tokens):
                bigram_space = f"{tok} {tokens[i + 1]}"
                bigram_join = f"{tok}{tokens[i + 1]}"
                if bigram_space in self.lexicon.word_scores:
                    bigram_hit = (bigram_space, self.lexicon.word_scores[bigram_space])
                elif bigram_join in self.lexicon.word_scores:
                    bigram_hit = (bigram_join, self.lexicon.word_scores[bigram_join])

            # [1차]: 바이그램 매칭 성공 시 2토큰을 소비하고, 실패 시 단일 토큰(Unigram)을 lookup()으로 조회합니다.
            # [2차]: 숙어로 찾았으면 2단어를 한꺼번에 채점하고, 아니면 현재 단어 1개를 사전에서 찾습니다.
            if bigram_hit is not None:
                matched_word, base_score = bigram_hit
                surface = f"{tok} {tokens[i + 1]}"
                span_end = i + 1
            else:
                lookup_res = self.lexicon.lookup(tok)
                if lookup_res is None:
                    i += 1
                    continue
                matched_word, base_score = lookup_res
                surface = tok
                span_end = i

            # [1차]: 규칙 적용 전 기본 점수를 복사하고 적용된 규칙 목록을 초기화합니다.
            # [2차]: 사전에서 꺼낸 기본 점수를 작업대 위에 올려놓습니다.
            final_score = base_score
            token_rules: list[str] = []

            # [1차]: 규칙 A — 앞쪽 1~2칸 윈도우에서 강조어/약화어를 탐색해 점수 배율을 곱합니다.
            # [2차]: 바로 앞에 '매우'가 있으면 점수를 1.5배 키우고, '조금'이 있으면 0.6배로 줄입니다.
            if self.use_intensifier:
                for back in (1, 2):
                    if i - back >= 0:
                        mod = self._get_modifier_weight(tokens[i - back])
                        if mod is not None:
                            weight, rule_name = mod
                            final_score *= weight
                            token_rules.append(rule_name)
                            applied_rules.append(rule_name)
                            break

            # [1차]: 규칙 B — 앞 1~2칸 전위 부정어('안', '못') 또는 뒤 1칸 후위 부정어('않다', '없다') 발견 시 부호를 반전합니다.
            # [2차]: 앞에 '안'이나 뒤에 '않다'가 붙어 있으면 "정반대 뜻!"이므로 플러스/마이너스 부호를 뒤집습니다.
            if self.use_negation:
                negated = False
                for back in (1, 2):
                    if i - back >= 0 and tokens[i - back] in self.lexicon.pre_negators:
                        final_score = -final_score
                        rule_name = f"전위부정({tokens[i - back]})"
                        token_rules.append(rule_name)
                        applied_rules.append(rule_name)
                        negated = True
                        break
                if not negated and (span_end + 1) < len(tokens):
                    next_tok = tokens[span_end + 1]
                    if self._is_post_negator(next_tok):
                        final_score = -final_score
                        rule_name = f"후위부정({next_tok})"
                        token_rules.append(rule_name)
                        applied_rules.append(rule_name)

            # [1차]: 규칙 C — 역접 접속사('하지만' 등) 이후에 등장한 핵심 절의 감성 점수에 1.3배 가중치를 부여합니다.
            # [2차]: "배송은 빠르지만 제품이 최악"에서 '하지만' 뒤의 진짜 결론에 1.3배 힘을 실어줍니다.
            if self.use_contrast and contrast_idx != -1 and i > contrast_idx:
                final_score *= 1.3
                rule_name = f"역접강조({tokens[contrast_idx]})"
                token_rules.append(rule_name)
                applied_rules.append(rule_name)

            # [1차]: 채점 근거(SentimentToken)를 기록하고 원점수·최종점수를 누적한 뒤 다음 미소비 토큰으로 이동합니다.
            # [2차]: 이 단어의 채점 영수증을 철하고 총점에 더한 뒤 다음 단어로 넘어갑니다.
            matched_tokens.append(
                SentimentToken(
                    surface=surface,
                    matched_word=matched_word,
                    base_score=base_score,
                    final_score=final_score,
                    rules_applied=tuple(token_rules),
                )
            )
            raw_total += base_score
            total_score += final_score
            i = span_end + 1

        # [1차]: 최종 합산 점수를 임계값(threshold)과 비교하여 positive / negative / neutral 라벨을 결정합니다.
        # [2차]: 총점이 0보다 크면 긍정, 작으면 부정, 딱 0이면 중립 도장을 찍습니다.
        if total_score > self.threshold:
            label = "positive"
        elif total_score < -self.threshold:
            label = "negative"
        else:
            label = "neutral"

        # [1차]: 최종 판정, 점수, 매칭 토큰 목록, 적용 규칙 목록을 SentimentResult 객체로 반환합니다.
        # [2차]: 모든 채점 근거가 투명하게 담긴 최종 감성 성적표를 돌려줍니다.
        return SentimentResult(
            text=text,
            label=label,
            score=total_score,
            raw_score=raw_total,
            matched_tokens=matched_tokens,
            applied_rules=applied_rules,
        )
