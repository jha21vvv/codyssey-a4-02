"""Regex-based Information Extraction module using Python built-in `re`."""

# [1차]: 파이썬 타입 힌트 문자열 지연 평가를 활성화합니다.
# [2차]: 설계도의 타입 이름표를 유연하게 읽도록 호환 옵션을 켭니다.
from __future__ import annotations

# [1차]: 추출된 날짜의 달력 유효성(윤년, 1~12월, 1~31일) 검증과 ISO 8601 변환을 위해 datetime을 가져옵니다.
# [2차]: "2023년 2월 29일" 같은 가짜 날짜를 걸러내는 공식 달력 검수원을 가져옵니다.
import datetime

# [1차]: 과제 제약 조건에 따라 파이썬 내장 정규표현식 엔진 re 모듈을 가져옵니다.
# [2차]: 텍스트 속에서 정해진 모양의 글자를 쏙쏙 찾아내는 패턴 스캐너(re)를 가져옵니다.
import re

# [1차]: 배치 처리 함수의 입력 타입(반복 가능 객체)을 명시하기 위해 Iterable을 가져옵니다.
# [2차]: 여러 문장이 줄 서서 들어오는 바구니 이름표를 가져옵니다.
from typing import Iterable

# [1차]: 단일 추출 엔티티와 추출 결과 묶음 데이터클래스를 가져옵니다.
# [2차]: 뽑아낸 정보를 규격화해 담는 표준 카드와 바인더 양식을 가져옵니다.
from src.models import ExtractedEntity, ExtractionResult


# [1차]: 5대 패턴(이메일, 전화번호, 날짜, 금액, URL) 추출 및 표준 정규화를 수행하는 클래스입니다.
# [2차]: 비정형 고객 문의에서 5가지 핵심 정보를 뽑아 깔끔한 표준 양식으로 정리해 주는 자동 스캐너입니다.
class InfoExtractor:
    """Extracts and normalizes 5 entity types (email, phone, date, amount, url).

    Every regular expression below includes explicit intent and matching-scope
    documentation as required by the assignment specification.
    """

    # -------------------------------------------------------------------------
    # 1. URL 정규표현식
    # 의도: 웹 주소(http/https 스킴 포함 또는 www. 시작)를 추출한다.
    # 매칭 범위:
    #   - 변형 1: https://www.example.com/path?query=value#frag
    #   - 변형 2: http://sub.domain.co.kr:8080/v1/users (포트번호 포함)
    #   - 변형 3: www.github.com/user/repo (스킴 생략 www 시작)
    # 경계 처리: 한글/공백/괄호/꺾쇠를 만나면 매칭을 중단하여 한국어 조사 결합 방지.
    # -------------------------------------------------------------------------
    # [1차]: (?<!@)로 이메일 도메인 오탐을 막고, https?:// 또는 www.로 시작하는 URL을 명명 그룹(?P<url>)로 캡처합니다.
    # [2차]: '@' 뒤가 아니면서 'http://'나 'www.'로 시작하는 웹 주소를 한글 조사 직전까지 정확히 집어냅니다.
    URL_PATTERN = re.compile(
        r"(?<!@)(?P<url>(?:https?://|www\.)[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?::\d{2,5})?(?:/[^\s<>\"'()가-힣]*)?)",
        re.IGNORECASE,
    )

    # -------------------------------------------------------------------------
    # 2. 이메일 정규표현식
    # 의도: 표준 RFC 로컬파트@도메인.TLD 형식의 이메일 주소를 추출한다.
    # 매칭 범위:
    #   - 변형 1: user@domain.com (기본 형식)
    #   - 변형 2: user.name+tag@sub.domain.co.kr (다중 서브도메인 및 +/_/- 포함)
    #   - 변형 3: DEV_OPS@my-service.io (대문자 포함 -> 소문자 정규화)
    # 경계 처리: 문장 말미 마침표(. 뒤 공백/끝)는 허용하되 도메인 확장(.abc)은 끊지 않도록 전방탐색 적용.
    # -------------------------------------------------------------------------
    # [1차]: 앞뒤 부정형 전후방탐색으로 부분 매칭을 차단하고 로컬@도메인.TLD(2자+)를 캡처합니다.
    # [2차]: 아이디@도메인.확장자 모양을 찾되, 문장 끝에 찍힌 마침표(.) 때문에 이메일이 누락되지 않게 보호합니다.
    EMAIL_PATTERN = re.compile(
        r"(?<![A-Za-z0-9._%+-])"
        r"(?P<email>[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})"
        r"(?![A-Za-z0-9_%+-])(?!\.[A-Za-z0-9])"
    )

    # -------------------------------------------------------------------------
    # 3. 날짜 정규표현식 (4가지 변형 패턴)
    # 의도: 한글 표기, 구분자 표기(-, /, .), 8자리 연속 숫자, 영문 월 표기를 ISO 8601로 통일.
    # 매칭 범위:
    #   - 변형 1 (한글): 2024년 1월 15일, 2024년 03월 05일
    #   - 변형 2 (구분자): 2024-01-15, 2024/01/15, 2024.01.15., 24/5/7, 2025. 11. 3
    #   - 변형 3 (연속 8자리): 20241225 (1900~2099년 범위 제한)
    #   - 변형 4 (영문 월): Jan 15, 2024 / March 3, 2025
    # -------------------------------------------------------------------------
    # [1차]: 1900~2099년 한글 '년/월/일' 날짜 형식을 명명 그룹(year, month, day)으로 캡처합니다.
    # [2차]: "2024년 1월 15일"처럼 한글 단위가 들어간 날짜에서 연·월·일 숫자만 쏙 뽑아냅니다.
    DATE_KO_PATTERN = re.compile(
        r"(?P<year>(?:19|20)\d{2})\s*년\s*(?P<month>0?[1-9]|1[0-2])\s*월\s*(?P<day>0?[1-9]|[12]\d|3[01])\s*일"
    )
    # [1차]: 역참조(?P=sep)로 앞뒤 구분자가 동일한 경우만 허용하고 (?<![\dA-Za-z])로 버전(v2024.1.5) 오탐을 막습니다.
    # [2차]: '-', '/', '.' 기호로 나뉜 날짜를 잡되, 'v2024.1.5' 같은 프로그램 버전 번호는 날짜로 착각하지 않게 막습니다.
    DATE_SEP_PATTERN = re.compile(
        r"(?<![\dA-Za-z])"
        r"(?P<year>(?:19|20)\d{2}|\d{2})"
        r"(?P<sep>[-/.])\s*"
        r"(?P<month>0?[1-9]|1[0-2])"
        r"(?P=sep)\s*"
        r"(?P<day>0?[1-9]|[12]\d|3[01])\.?"
        r"(?!\d)"
    )
    # [1차]: 앞뒤 숫자가 없는 독립된 8자리 YYYYMMDD 형식을 캡처합니다.
    # [2차]: '20241225'처럼 기호 없이 붙어 쓴 8자리 날짜를 연·월·일로 쪼개 캡처합니다.
    DATE_COMPACT_PATTERN = re.compile(
        r"(?<!\d)(?P<year>(?:19|20)\d{2})(?P<month>0[1-9]|1[0-2])(?P<day>0[1-9]|[12]\d|3[01])(?!\d)"
    )
    # [1차]: 영문 월 약어/전체명(Jan~Dec) + 일 + 연도 형식을 대소문자 무시로 캡처합니다.
    # [2차]: "Jan 15, 2024" 같은 영어식 날짜 표기를 찾아냅니다.
    DATE_EN_PATTERN = re.compile(
        r"\b(?P<month>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\.?\s+(?P<day>0?[1-9]|[12]\d|3[01]),?\s+(?P<year>(?:19|20)\d{2})\b",
        re.IGNORECASE,
    )

    # [1차]: 영문 월 앞 3글자 소문자를 1~12 정수로 변환하는 조회 테이블입니다.
    # [2차]: 'jan'→1월, 'dec'→12월로 바꿔주는 영한 달력 번역표입니다.
    EN_MONTH_MAP = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }

    # -------------------------------------------------------------------------
    # 4. 금액 정규표현식 (3가지 계열)
    # 의도: 원화(숫자+원, 한글 단위 복합 표현) 및 외화($, USD, €, ¥)를 수치로 정규화.
    # 매칭 범위:
    #   - 변형 1 (한글 단위 복합 원화): 1억 2천만원, 3만 5천원, 50만원, 2억 5000만원, 5천원
    #   - 변형 2 (아라비아 숫자 원화): 10,000원, 15000원
    #   - 변형 3 (외화): $100, $1,250.50, USD 300, €50, ¥10,000
    # -------------------------------------------------------------------------
    # [1차]: 숫자+한글단위(연속 단위 '천만' 포함) 조합 뒤에 '원'이 붙은 복합 금액 표현을 캡처합니다.
    # [2차]: '1억 2천만원'이나 '3만 5천원'처럼 숫자와 한글 돈 단위가 섞인 금액을 한 번에 잡습니다.
    AMOUNT_KO_UNIT_PATTERN = re.compile(
        r"(?<!\d)(?P<expr>(?:\d+(?:\.\d+)?\s*(?:조|억|만|천|백)+\s*)+)원"
    )
    # [1차]: 3자리 콤마 구분 또는 연속 아라비아 숫자 뒤에 '원'이 붙은 원화 금액을 캡처합니다.
    # [2차]: '10,000원', '15000원' 같은 기본 원화 가격표를 찾아냅니다.
    AMOUNT_KRW_NUM_PATTERN = re.compile(
        r"(?<!\d)(?P<num>\d{1,3}(?:,\d{3})+|\d+)\s*원"
    )
    # [1차]: 통화 기호($, €, ¥) 또는 3자리 ISO 통화 코드(USD, EUR, JPY, KRW) + 금액 숫자를 캡처합니다.
    # [2차]: '$100', 'USD 300', '€50', '¥10,000' 같은 해외 화폐 가격표를 찾아냅니다.
    AMOUNT_FOREIGN_PATTERN = re.compile(
        r"(?:(?P<sym>\$|€|¥)\s*(?P<val1>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?))"
        r"|(?:(?P<code>USD|EUR|JPY|KRW)\s*(?P<val2>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?))",
        re.IGNORECASE,
    )

    # [1차]: 외화 기호를 표준 ISO 4217 통화 코드로 매핑하는 딕셔너리입니다.
    # [2차]: '$' 기호는 'USD'로, '€'는 'EUR'로 표준 이름표를 붙여주는 변환표입니다.
    CURRENCY_SYMBOL_MAP = {"$": "USD", "€": "EUR", "¥": "JPY"}

    # -------------------------------------------------------------------------
    # 5. 전화번호 정규표현식 (4가지 변형 패턴)
    # 의도: 국내 휴대폰, 유선전화(서울/지역), 대표번호, 국제번호(+82)를 하이픈 형식으로 통일.
    # 매칭 범위:
    #   - 변형 1 (국제번호): +82-10-4444-5555 -> 010-4444-5555
    #   - 변형 2 (구분자/괄호 포함 국내번호): 010-1234-5678, 02-123-4567, (02) 555-6666,
    #                                    010.2222.3333, 010 7777 8888, 080-123-4567
    #   - 변형 3 (구분자 없는 휴대폰): 01098765432 -> 010-9876-5432
    #   - 변형 4 (대표번호): 1588-1234, 1577-0000, 1600-1234
    # -------------------------------------------------------------------------
    # [1차]: 국가코드 +82로 시작하는 한국 국제 전화번호를 지역/중간/끝자리 그룹으로 캡처합니다.
    # [2차]: '+82-10-4444-5555' 같은 해외 로밍 번호를 국내 번호로 바꿀 수 있게 잡아냅니다.
    PHONE_INTL_PATTERN = re.compile(
        r"(?<!\d)\+82[-\s.]?(?P<area>1[016789]|2|[3-6]\d|70|80)[-\s.]?(?P<mid>\d{3,4})[-\s.]?(?P<last>\d{4})(?!\d)"
    )
    # [1차]: 괄호 지역번호 (02) 또는 일반 지역·휴대폰 국번에 하이픈/공백/점이 섞인 국내 전화번호를 캡처합니다.
    # [2차]: '010-1234-5678', '(02) 555-6666', '010.2222.3333' 등 다양한 국내 번호 표기를 모두 잡습니다.
    PHONE_DOMESTIC_PATTERN = re.compile(
        r"(?<!\d)(?:\((?P<area_p>02|0[3-6]\d|070|080|01[016789])\)|(?P<area>02|0[3-6]\d|070|080|01[016789]))"
        r"[-\s.]?(?P<mid>\d{3,4})[-\s.](?P<last>\d{4})(?!\d)"
    )
    # [1차]: 구분자 없이 11자리로 붙어 입력된 010/011 등 휴대폰 번호를 캡처합니다.
    # [2차]: '01098765432'처럼 하이픈 없이 급하게 적은 휴대폰 번호를 3-4-4로 끊어 잡습니다.
    PHONE_COMPACT_MOBILE_PATTERN = re.compile(
        r"(?<!\d)(?P<area>01[016789])(?P<mid>\d{4})(?P<last>\d{4})(?!\d)"
    )
    # [1차]: 15xx, 16xx, 18xx 형식의 8자리 고객센터 대표번호를 캡처합니다.
    # [2차]: '1588-1234' 같은 8자리 고객센터 대표번호를 찾아냅니다.
    PHONE_REP_PATTERN = re.compile(
        r"(?<!\d)(?P<prefix>1[568]\d{2})-(?P<last>\d{4})(?!\d)"
    )

    # [1차]: 후보 구간 [start, end)가 이미 점유된(occupied) 구간들과 1글자라도 겹치는지 판별합니다.
    # [2차]: "여긴 이미 앞선 스캐너가 형광펜으로 예약한 자리인가?"를 확인하는 충돌 검사기입니다.
    @staticmethod
    def _is_overlapping(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
        """Return True if [start, end) overlaps any already claimed character span."""
        for occ_start, occ_end in occupied:
            if start < occ_end and end > occ_start:
                return True
        return False

    # [1차]: URL 끝에 달라붙은 문장부호(.,;:!?"'<>)를 rstrip으로 제거합니다.
    # [2차]: 문장 끝 마침표나 꺾쇠가 링크 주소에 잘못 딸려 들어오는 것을 가위로 다듬습니다.
    @staticmethod
    def _strip_url_trailing(raw_url: str) -> str:
        """Trim trailing sentence punctuation that is not part of the URL."""
        return raw_url.rstrip(".,;:!?\"'<>")

    # [1차]: www. 시작 시 https://를 보완하고 스킴과 호스트 부분만 소문자로 정규화(경로 대소문자는 유지)합니다.
    # [2차]: 스킴이 빠진 주소에 'https://'를 붙여주고, 도메인만 소문자로 깔끔하게 정돈합니다.
    @staticmethod
    def _normalize_url(raw_url: str) -> str:
        """Normalize URL by ensuring https:// scheme and lowercasing host."""
        cleaned = InfoExtractor._strip_url_trailing(raw_url)
        if cleaned.lower().startswith("www."):
            cleaned = "https://" + cleaned
        scheme_end = cleaned.find("://")
        if scheme_end == -1:
            return cleaned
        scheme = cleaned[:scheme_end].lower()
        rest = cleaned[scheme_end + 3 :]
        slash_idx = rest.find("/")
        if slash_idx == -1:
            return f"{scheme}://{rest.lower()}"
        host = rest[:slash_idx].lower()
        path = rest[slash_idx:]
        return f"{scheme}://{host}{path}"

    # [1차]: URL_PATTERN으로 텍스트를 순회하며 미점유 구간의 URL을 추출·정규화하고 구간을 점유 기록합니다.
    # [2차]: 1순위 스캐너로 웹 주소를 모두 뽑아내고, 다른 스캐너가 못 건드리게 예약석 스티커를 붙입니다.
    def extract_urls(
        self, text: str, occupied: list[tuple[int, int]] | None = None
    ) -> list[ExtractedEntity]:
        """Extract and normalize URLs from text."""
        results: list[ExtractedEntity] = []
        used = occupied if occupied is not None else []
        for match in self.URL_PATTERN.finditer(text):
            raw = self._strip_url_trailing(match.group("url"))
            start = match.start("url")
            end = start + len(raw)
            if self._is_overlapping(start, end, used):
                continue
            normalized = self._normalize_url(raw)
            results.append(
                ExtractedEntity(
                    entity_type="url",
                    raw_text=raw,
                    normalized=normalized,
                    start=start,
                    end=end,
                )
            )
            used.append((start, end))
        return results

    # [1차]: EMAIL_PATTERN으로 이메일을 추출하고 소문자 정규화한 뒤 점유 구간에 등록합니다.
    # [2차]: 2순위 스캐너로 이메일 주소를 뽑아 소문자로 통일해 기록합니다.
    def extract_emails(
        self, text: str, occupied: list[tuple[int, int]] | None = None
    ) -> list[ExtractedEntity]:
        """Extract and lowercase-normalize email addresses from text."""
        results: list[ExtractedEntity] = []
        used = occupied if occupied is not None else []
        for match in self.EMAIL_PATTERN.finditer(text):
            raw = match.group("email")
            start, end = match.start("email"), match.end("email")
            if self._is_overlapping(start, end, used):
                continue
            results.append(
                ExtractedEntity(
                    entity_type="email",
                    raw_text=raw,
                    normalized=raw.lower(),
                    start=start,
                    end=end,
                )
            )
            used.append((start, end))
        return results

    # [1차]: 2자리 연도를 2000년대로 보정하고 datetime.date로 실제 달력 존재 여부를 검증해 ISO 8601로 반환합니다.
    # [2차]: '24'는 '2024'로 바꾸고, 진짜 달력에 있는 날인지 확인해 'YYYY-MM-DD' 표준 날짜로 변환합니다.
    @staticmethod
    def _validate_and_format_date(year: int, month: int, day: int) -> str | None:
        """Validate calendar date and return ISO 8601 string (YYYY-MM-DD)."""
        if year < 100:
            year += 2000
        try:
            dt = datetime.date(year, month, day)
        except ValueError:
            return None
        return dt.isoformat()

    # [1차]: 4가지 날짜 패턴(한글→영문→구분자→8자리연속)을 순서대로 탐색하여 ISO 8601로 정규화합니다.
    # [2차]: 4종류의 날짜 모양을 차례로 훑어 달력 검수를 통과한 진짜 날짜만 표준 형식으로 모읍니다.
    def extract_dates(
        self, text: str, occupied: list[tuple[int, int]] | None = None
    ) -> list[ExtractedEntity]:
        """Extract and normalize dates to ISO 8601 format (YYYY-MM-DD)."""
        results: list[ExtractedEntity] = []
        used = occupied if occupied is not None else []

        # [1차]: 중복 스팬 검사와 달력 검증을 통과한 날짜만 결과 및 점유 리스트에 추가하는 내부 헬퍼입니다.
        # [2차]: "이미 예약된 자리가 아니고, 진짜 달력 날짜인가?"를 확인해 통과한 날짜만 바구니에 담습니다.
        def _try_add(
            start: int, end: int, raw: str, year: int, month: int, day: int
        ) -> None:
            if self._is_overlapping(start, end, used):
                return
            iso_date = self._validate_and_format_date(year, month, day)
            if iso_date is None:
                return
            results.append(
                ExtractedEntity(
                    entity_type="date",
                    raw_text=raw,
                    normalized=iso_date,
                    start=start,
                    end=end,
                )
            )
            used.append((start, end))

        for m in self.DATE_KO_PATTERN.finditer(text):
            _try_add(
                m.start(),
                m.end(),
                m.group(0),
                int(m.group("year")),
                int(m.group("month")),
                int(m.group("day")),
            )

        for m in self.DATE_EN_PATTERN.finditer(text):
            month_key = m.group("month")[:3].lower()
            _try_add(
                m.start(),
                m.end(),
                m.group(0),
                int(m.group("year")),
                self.EN_MONTH_MAP[month_key],
                int(m.group("day")),
            )

        for m in self.DATE_SEP_PATTERN.finditer(text):
            raw = m.group(0).rstrip(".")
            end = m.start() + len(raw)
            _try_add(
                m.start(),
                end,
                raw,
                int(m.group("year")),
                int(m.group("month")),
                int(m.group("day")),
            )

        for m in self.DATE_COMPACT_PATTERN.finditer(text):
            _try_add(
                m.start(),
                m.end(),
                m.group(0),
                int(m.group("year")),
                int(m.group("month")),
                int(m.group("day")),
            )

        # [1차]: 문장 내 등장 위치(start) 기준으로 오름차순 정렬하여 반환합니다.
        # [2차]: 글 앞쪽에서 나온 날짜부터 순서대로 가지런히 줄 세워 돌려줍니다.
        results.sort(key=lambda e: e.start)
        return results

    # [1차]: '1억 2천만', '3만 5천' 같은 한글 복합 단위 표현을 소단위(section)와 대단위(total) 누적으로 정수 환산합니다.
    # [2차]: '2천만'에서 '2천'을 먼저 모아둔 뒤 '만'을 만나면 10,000을 곱해 20,000,000으로 계산하는 한글 금액 계산기입니다.
    @staticmethod
    def _parse_korean_amount(expr: str) -> int:
        """Convert Korean unit expression (e.g., '1억 2천만', '3만 5천') to integer KRW."""
        large_units = {"조": 10**12, "억": 10**8, "만": 10**4}
        small_units = {"천": 10**3, "백": 10**2, "십": 10}

        tokens = re.findall(r"(\d+(?:\.\d+)?)?\s*(조|억|만|천|백|십)", expr)
        total = 0.0
        section = 0.0

        for num_str, unit in tokens:
            val = float(num_str) if num_str else 1.0
            if unit in small_units:
                section += val * small_units[unit]
            elif unit in large_units:
                if not num_str:
                    # [1차]: '2천만'처럼 숫자 없이 대단위가 이어지면 누적 소단위(section)에 대단위를 곱합니다.
                    # [2차]: '2천' 뒤에 바로 '만'이 오면 모아둔 2,000에 10,000을 곱해 2천만으로 만듭니다.
                    total += (section if section > 0 else 1.0) * large_units[unit]
                    section = 0.0
                elif section > 0:
                    total += (section + val) * large_units[unit]
                    section = 0.0
                else:
                    total += val * large_units[unit]

        total += section
        return int(round(total))

    # [1차]: 정수값인 float(예: 100.0)은 소수점을 떼어 '100'으로, 소수값(1250.5)은 그대로 문자열화합니다.
    # [2차]: 딱 떨어지는 돈은 '.0'을 떼어 깔끔하게 정수로 보여줍니다.
    @staticmethod
    def _format_numeric(value: float) -> str:
        """Format float cleanly without trailing '.0' when integral."""
        if value.is_integer():
            return str(int(value))
        return f"{value:g}"

    # [1차]: 한글 단위 원화 → 아라비아 숫자 원화 → 외화 순으로 금액을 추출하고 정수/수치 메타데이터와 함께 반환합니다.
    # [2차]: 3가지 돈 표기 방식을 순서대로 찾아 표준 화폐 코드와 정확한 숫자로 환산합니다.
    def extract_amounts(
        self, text: str, occupied: list[tuple[int, int]] | None = None
    ) -> list[ExtractedEntity]:
        """Extract monetary amounts and normalize to currency + integer/numeric value."""
        results: list[ExtractedEntity] = []
        used = occupied if occupied is not None else []

        # [1차]: 변형 1 — 한글 단위 복합 원화('1억 2천만원', '50만원', '3만 5천원')를 추출합니다.
        # [2차]: 한글 돈 단위가 들어간 금액을 먼저 찾아 정수로 바꿉니다.
        for m in self.AMOUNT_KO_UNIT_PATTERN.finditer(text):
            start, end = m.start(), m.end()
            if self._is_overlapping(start, end, used):
                continue
            value_int = self._parse_korean_amount(m.group("expr"))
            results.append(
                ExtractedEntity(
                    entity_type="amount",
                    raw_text=m.group(0),
                    normalized=f"KRW {value_int}",
                    start=start,
                    end=end,
                    metadata={"currency": "KRW", "value": value_int},
                )
            )
            used.append((start, end))

        # [1차]: 변형 2 — 콤마 포함/미포함 아라비아 숫자 원화('10,000원', '15000원')를 추출합니다.
        # [2차]: 숫자 뒤에 '원'이 붙은 금액에서 쉼표를 떼어내고 정수값으로 변환합니다.
        for m in self.AMOUNT_KRW_NUM_PATTERN.finditer(text):
            start, end = m.start(), m.end()
            if self._is_overlapping(start, end, used):
                continue
            value_int = int(m.group("num").replace(",", ""))
            results.append(
                ExtractedEntity(
                    entity_type="amount",
                    raw_text=m.group(0),
                    normalized=f"KRW {value_int}",
                    start=start,
                    end=end,
                    metadata={"currency": "KRW", "value": value_int},
                )
            )
            used.append((start, end))

        # [1차]: 변형 3 — 외화 기호($, €, ¥) 및 코드(USD, EUR, JPY, KRW) 금액을 추출합니다.
        # [2차]: 달러·유로·엔화 금액을 국제 표준 통화 코드와 숫자로 정리합니다.
        for m in self.AMOUNT_FOREIGN_PATTERN.finditer(text):
            start, end = m.start(), m.end()
            if self._is_overlapping(start, end, used):
                continue
            if m.group("sym"):
                currency = self.CURRENCY_SYMBOL_MAP[m.group("sym")]
                raw_num = m.group("val1").replace(",", "")
            else:
                currency = m.group("code").upper()
                raw_num = m.group("val2").replace(",", "")
            value_float = float(raw_num)
            value_clean: int | float = (
                int(value_float) if value_float.is_integer() else value_float
            )
            results.append(
                ExtractedEntity(
                    entity_type="amount",
                    raw_text=m.group(0),
                    normalized=f"{currency} {self._format_numeric(value_float)}",
                    start=start,
                    end=end,
                    metadata={"currency": currency, "value": value_clean},
                )
            )
            used.append((start, end))

        results.sort(key=lambda e: e.start)
        return results

    # [1차]: 국제(+82) → 국내 구분자/괄호 → 연속 11자리 휴대폰 → 대표번호(1588) 순으로 추출해 하이픈 형식으로 통일합니다.
    # [2차]: 4가지 형태의 전화번호를 찾아 모두 '010-1234-5678'처럼 하이픈(-)이 들어간 통일 양식으로 바꿉니다.
    def extract_phones(
        self, text: str, occupied: list[tuple[int, int]] | None = None
    ) -> list[ExtractedEntity]:
        """Extract phone numbers and normalize to hyphen-separated format."""
        results: list[ExtractedEntity] = []
        used = occupied if occupied is not None else []

        for m in self.PHONE_INTL_PATTERN.finditer(text):
            start, end = m.start(), m.end()
            if self._is_overlapping(start, end, used):
                continue
            area = "0" + m.group("area")
            normalized = f"{area}-{m.group('mid')}-{m.group('last')}"
            results.append(
                ExtractedEntity(
                    entity_type="phone",
                    raw_text=m.group(0),
                    normalized=normalized,
                    start=start,
                    end=end,
                )
            )
            used.append((start, end))

        for m in self.PHONE_DOMESTIC_PATTERN.finditer(text):
            start, end = m.start(), m.end()
            if self._is_overlapping(start, end, used):
                continue
            area = m.group("area_p") or m.group("area")
            normalized = f"{area}-{m.group('mid')}-{m.group('last')}"
            results.append(
                ExtractedEntity(
                    entity_type="phone",
                    raw_text=m.group(0),
                    normalized=normalized,
                    start=start,
                    end=end,
                )
            )
            used.append((start, end))

        for m in self.PHONE_COMPACT_MOBILE_PATTERN.finditer(text):
            start, end = m.start(), m.end()
            if self._is_overlapping(start, end, used):
                continue
            normalized = f"{m.group('area')}-{m.group('mid')}-{m.group('last')}"
            results.append(
                ExtractedEntity(
                    entity_type="phone",
                    raw_text=m.group(0),
                    normalized=normalized,
                    start=start,
                    end=end,
                )
            )
            used.append((start, end))

        for m in self.PHONE_REP_PATTERN.finditer(text):
            start, end = m.start(), m.end()
            if self._is_overlapping(start, end, used):
                continue
            normalized = f"{m.group('prefix')}-{m.group('last')}"
            results.append(
                ExtractedEntity(
                    entity_type="phone",
                    raw_text=m.group(0),
                    normalized=normalized,
                    start=start,
                    end=end,
                )
            )
            used.append((start, end))

        results.sort(key=lambda e: e.start)
        return results

    # [1차]: URL→Email→Date→Amount→Phone 고정 우선순위로 공유 occupied 리스트를 전달하며 5대 추출기를 실행합니다.
    # [2차]: 5명의 스캐너를 충돌 없는 우선순위 순서대로 투입해 문장 속 모든 핵심 정보를 중복 없이 수확합니다.
    def extract_all(self, text: str | None) -> ExtractionResult:
        """Run all 5 extractors with priority span masking to prevent overlaps.

        Priority order: URL -> Email -> Date -> Amount -> Phone.
        """
        # [1차]: 빈 문자열이나 None 입력 시 빈 ExtractionResult를 즉시 반환합니다.
        # [2차]: 빈 종이가 들어오면 헛수고하지 않고 빈 바인더를 돌려줍니다.
        if not text:
            return ExtractionResult(text="", entities=[])

        occupied: list[tuple[int, int]] = []
        entities: list[ExtractedEntity] = []
        for extractor in (
            self.extract_urls,
            self.extract_emails,
            self.extract_dates,
            self.extract_amounts,
            self.extract_phones,
        ):
            entities.extend(extractor(text, occupied=occupied))

        # [1차]: 최종 엔티티를 원문 등장 오프셋(start, end) 순으로 정렬합니다.
        # [2차]: 뽑아낸 정보 카드를 문장에 등장한 순서대로 가지런히 정렬합니다.
        entities.sort(key=lambda e: (e.start, e.end))
        return ExtractionResult(text=text, entities=entities)

    # [1차]: 여러 문장에 대해 extract_all()을 일괄 수행하여 결과 리스트를 반환합니다.
    # [2차]: 문장 묶음을 받아 한꺼번에 정보 추출을 돌려줍니다.
    def extract_batch(self, texts: Iterable[str]) -> list[ExtractionResult]:
        """Run extraction over an iterable of texts."""
        return [self.extract_all(t) for t in texts]
