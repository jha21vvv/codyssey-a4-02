# 📋 프로젝트 계획서 (PLAN.md) — 규칙 기반 정보 추출 및 감성 분석 파이프라인

> **과제명**: NLP Mission 2 — 규칙 기반 정보 추출(Information Extraction) 및 감성 사전 기반 감성 분석 시스템  
> **핵심 질문**: *"규칙으로 언어를 정의할 수 있는가?"*  
> **실무 시나리오**: 고객 문의·리뷰 텍스트에서 연락처·날짜·금액·URL 등 핵심 엔티티를 정규표현식으로 추출 및 정규화하고, 감성 사전과 언어 규칙(부정어·강조어·이중부정)을 적용하여 감성(긍정/부정/중립)을 판별하는 통합 파이프라인 구축

---

## 1. 과제 요구사항 분해 및 제약 조건

### 1.1 핵심 기능 요구사항
1. **정규표현식 기반 정보 추출 (`src/info_extractor.py`)**
   - 5가지 필수 패턴 추출: **이메일(`email`)**, **전화번호(`phone`)**, **날짜(`date`)**, **금액(`amount`)**, **URL(`url`)**
   - 각 패턴별 **최소 3가지 이상의 변형** 처리
   - 추출 결과를 **정규화된 표준 형식**으로 반환:
     - 이메일: 소문자 정규화 (`user@domain.com`)
     - 전화번호: 하이픈(`-`) 구분 통일 형식 (`010-1234-5678`, `02-123-4567`, `1588-1234`)
     - 날짜: ISO 8601 형식 (`YYYY-MM-DD`, 유효 월/일 검증)
     - 금액: 정수값(및 통화 단위 메타데이터, 예: `1억 2천만원` → `120000000`)
     - URL: 스킴 보정(`https://`), 호스트 소문자화, 후행 문장부호/조사 제거
   - 모든 정규표현식에 **의도와 매칭 범위를 설명하는 상세 주석** 작성

2. **감성 사전 및 규칙 기반 감성 분석 (`src/sentiment_lexicon.py`, `src/sentiment_analyzer.py`)**
   - **외부 공개 감성 사전 활용**: KNU 한국어 감성사전 (`park1200656/KnuSentiLex`, `SentiWord_info.json`, 약 14,800+ 어휘) + 출처 명시
   - **도메인 특화 단어 추가**: 영화 리뷰 및 고객 문의 도메인 어휘 **최소 30개 이상** (목표: 50개) 직접 구축 (`data/domain_lexicon.json`)
   - **필수 감성 분석 규칙**:
     - 토큰화 및 한국어 어미/조사 기반 어간 정규화
     - 감성 사전 점수 합산
     - **부정어 반전** (전위 부정: `안 좋다`, `못 믿겠다` / 후위 부정: `좋지 않다`, `재미 없다`)
     - **강조어/약화어 가중치** (`매우`, `정말`, `너무` → ×1.5 / `조금`, `약간` → ×0.6)
     - **이중부정 단일 패턴 처리** (`나쁘지 않다`, `싫지 않다`, `지루하지 않다` 등 → 약한 긍정 보정)
   - **도전 과제(선택) 반영**: 역접 접속사(`하지만`, `그러나`, `근데`) 후절 가중치 적용 및 반어적 표현 탐지 힌트

3. **시스템 평가 및 오분류/실패 분석 (`src/evaluator.py`)**
   - **정보 추출 평가**: 직접 구성한 테스트 문장 **50개 이상** (5개 패턴 × 각 10문장 이상, 총 60문장 목표)으로 패턴별 정밀도(Precision)·재현율(Recall)·F1 산출 + **실패 사례 5건 이상** 유형별 분류 및 원인 분석
   - **감성 분석 평가**: 네이버 영화 리뷰(NSMC) 레이블 데이터 **100개 이상** (목표: 500개 균형 샘플)으로 정확도(Accuracy)·F1 산출 + **부정어/강조어 규칙 적용 전후 성능 비교** + **오분류 사례 10건 이상** 수집 및 원인 분석

### 1.2 개발 환경 및 제약 사항
- **Python**: 3.10 이상 (현재 환경: Python 3.11.5)
- **정규표현식**: Python 내장 `re` 모듈 필수 사용
- **핵심 모듈 Zero-Dependency 원칙**: `src/` 핵심 파이프라인은 외부 패키지 설치 오류(특히 Windows 환경 KoNLPy JVM 의존성 문제)를 원천 차단하기 위해 Python 표준 라이브러리(`re`, `json`, `csv`, `dataclasses`, `pathlib`, `argparse`)만으로 동작하도록 설계
- **시각화 및 테스트 환경**: `matplotlib`, `pytest`는 `requirements.txt`에 명시하여 다이어그램 생성 및 자동화 테스트에 활용

---

## 2. 모듈 설계 (SRP: 단일 책임 원칙)

```text
codyssey-a4-02/
├── data/
│   ├── SentiWord_info.json          # KNU 한국어 감성사전 (공개 데이터셋)
│   ├── domain_lexicon.json          # 도메인 특화 감성어 50개 + 부정어/강조어/이중부정 사전
│   ├── nsmc_eval_500.tsv            # NSMC 긍정/부정 균형 평가 데이터 (500건)
│   └── ie_test_dataset.json         # 정보 추출 테스트셋 (60문장 + 정답 레이블 + 실패 케이스)
├── src/
│   ├── __init__.py                  # 패키지 공개 API export
│   ├── models.py                    # 입출력·평가 지표 데이터클래스 정의
│   ├── info_extractor.py            # 정규표현식 5대 패턴 추출 및 정규화 엔진
│   ├── sentiment_lexicon.py         # KNU + 도메인 감성사전 로더 및 규칙 사전 관리
│   ├── sentiment_analyzer.py        # 토큰화·어간추출·부정어·강조어·이중부정 감성 분석기
│   ├── pipeline.py                  # 정보 추출 + 감성 분석 통합 실무 파이프라인
│   ├── evaluator.py                 # IE / 감성 분석 정량 평가 및 실패·오분류 수집기
│   └── cli.py                       # UTF-8 안전 CLI 인터페이스
├── tests/
│   └── test_nlp_pipeline.py         # 초고속 Mock/단위 테스트 (외부 네트워크 Zero)
├── scripts/
│   ├── download_datasets.py         # 공개 데이터셋 다운로드 및 샘플링 스크립트
│   ├── generate_diagrams_matplotlib.py  # 고해상도 아키텍처/벤치마크 PNG 5종 생성
│   ├── verify_requirements.py       # 평가자 원클릭 시각적 검증 러너
│   └── build_notebooklm_source.py   # NotebookLM용 순수 소스 텍스트 빌더
├── diagrams/                        # Matplotlib 생성 PNG 다이어그램 (상대경로 임베딩)
├── study/
│   ├── 핵심_코드_스터디.md           # Phase 8: 핵심 코드 8선 단어분해·비유 2단 주석
│   └── 3개월차_주니어_완전정복_가이드.md # Phase 9: 전문용어 선정의·차트 선해독 완전해설서
├── PLAN.md                          # Step 1: 프로젝트 설계 계획서
├── 스터디.md                         # Step 4: 과제 원문 수록·요구사항 1:1 매핑·다이어그램 해설
├── REPORT.md                        # Step 5: 종합 엔지니어링·성능평가·실패사례 분석 리포트
├── README.md                        # 최종 제출용 요약·평가 리포트·설치/실행·평가자 검증 가이드
├── NOTEBOOKLM_FULL_SOURCE.txt       # Step 6: NotebookLM용 순수 프로덕션 소스 통합본
├── NOTEBOOKLM_GUIDE.md              # Step 6: NotebookLM 팟캐스트 기획 및 프롬프트 가이드
└── requirements.txt                 # 실행 및 시각화/테스트 환경 패키지 명세
```

---

## 3. 예외 처리 및 엣지 케이스 방어 규격

1. **겹침(Overlap) 충돌 방어**: URL 내부의 날짜(`.../2024-01-15/news`)나 이메일 내부의 숫자/도메인(`user@domain.com`이 URL로 오인)이 다른 패턴으로 중복 추출되지 않도록 우선순위 스팬 마스킹(Span Masking) 적용 (`url` → `email` → `date` → `amount` → `phone`).
2. **날짜 유효성 검증**: `2024-13-45` 같은 비유효 달력 날짜를 `datetime.date` 검증으로 필터링.
3. **한글 복합 금액 파싱**: `1억 2천만원`, `3만 5천원`, `50만원`, `2억 5000만원`, `10,000원`, `$100` 등 한글 수사·단위 조합과 외화 기호를 정확히 정수/수치로 환산.
4. **Windows 콘솔 UTF-8 방어**: CLI 및 검증 러너 실행 시 `sys.stdout.reconfigure(encoding="utf-8")`로 한글 깨짐 방지.
5. **빈 입력 및 특수문자 입력 방어**: 빈 문자열, 공백 전용 문자열, None 입력 시 예외 없이 안전한 기본 결과 반환.
6. **이미지 상대경로 강제**: 모든 마크다운 문서에서 절대경로(`file:///...`) 금지, `diagrams/*.png` 또는 `../diagrams/*.png` 상대경로만 사용.

---

## 4. 확장성 설계: 패턴 추가 · 사전 확장 · 버전 관리 · CI 회귀 파이프라인

### 4.1 신규 정규표현식 패턴 추가 절차 (5-Step Guide)
기존 5대 패턴 외에 새로운 엔티티(예: 사업자등록번호 `biz_no`, 주문번호 `order_id`, 우편번호 `zipcode`)를 추가할 때는 아래 표준 절차를 따릅니다.

1. **패턴 및 주석 정의 (`src/info_extractor.py`)**: 클래스 상수로 `re.compile()` 패턴을 추가하고, 상단 블록 주석에 **의도·변형 3종 이상·경계 처리(Lookaround)**를 명시합니다.
2. **추출·정규화 메서드 작성 (`extract_<type>()`)**: `occupied: list[tuple[int, int]] | None`을 인자로 받아 `_is_overlapping()` 검사 후 표준화된 `ExtractedEntity`를 반환하고 `used.append((start, end))`로 스팬을 점유합니다.
3. **우선순위 스팬 마스킹 배치 (`extract_all()`)**: 다른 패턴을 포함할 가능성이 높은 긴/복합 패턴을 앞순위에 배치합니다. (기본 순서: `URL → Email → Date → Amount → Phone → [신규 패턴]`)
4. **출력 모델 및 평가기 등록 (`src/models.py`, `src/evaluator.py`)**: `ExtractionResult.to_dict()`의 `grouped` 딕셔너리와 `InformationExtractionEvaluator.PATTERNS` 튜플에 신규 패턴명을 추가합니다.
5. **회귀 테스트 및 벤치마크 확장 (`data/ie_test_dataset.json`, `tests/test_nlp_pipeline.py`)**: 변형 3종 이상 + 오탐 방어(Negative) 케이스를 추가하고 `pytest -v` 및 `python scripts/verify_requirements.py` 통과를 확인합니다.

### 4.2 감성 사전 포맷(Schema) 및 확장 방법
- **외부 기반 사전**: `data/SentiWord_info.json` (KNU 한국어 감성사전 원본 유지, 수정 금지)
- **도메인 확장 사전**: `data/domain_lexicon.json` (JSON UTF-8, `SentimentLexicon`이 KNU 위에 덮어써 도메인 우선순위 보장)

```json
{
  "metadata": {
    "schema_version": "1.0.0",
    "lexicon_version": "1.1.0",
    "updated_at": "2026-12-01",
    "base_lexicon_source": "KNU SentiLex",
    "domain_word_count": 60
  },
  "domain_words": { "신조어_또는_도메인어": 2 },
  "pre_negators": ["안", "못"],
  "post_negators": ["않다", "없다"],
  "intensifiers": { "매우": 1.5 },
  "diminishers": { "조금": 0.6 },
  "double_negation_patterns": [
    { "pattern": "나쁘지\\s*않", "score": 0.8, "label": "이중부정 설명" }
  ],
  "contrast_conjunctions": ["하지만", "그러나"]
}
```
- **확장 원칙**:
  - 극성 점수 범위는 `-2 ~ +2`(강조어 배율 `1.1 ~ 2.0`, 약화어 `0.4 ~ 0.9`)로 일관성을 유지합니다.
  - 신규 도메인(예: 금융/의료/법률) 적용 시 `domain_lexicon_<domain>.json` 파일을 별도로 두고 `SentimentLexicon(domain_path=...)`로 주입(DI)하여 핵심 코드 수정 없이 교체할 수 있습니다.

### 4.3 규칙 및 사전 버전 관리 절차 (Semantic Versioning)
- **버전 체계**: `MAJOR.MINOR.PATCH` (`data/domain_lexicon.json`의 `metadata.schema_version` / `lexicon_version` 및 Git Tag로 관리)
  - `MAJOR`: 사전 JSON 스키마 구조 변경, 정규화 출력 포맷의 하위 호환성 깨짐(Breaking Change)
  - `MINOR`: 신규 IE 패턴 추가, 도메인 감성어/이중부정 패턴 확장
  - `PATCH`: 기존 정규식 오탐/누락 버그 수정, 개별 어휘 점수 미세 조정
- **릴리스·병합 기준**: 모든 규칙/사전 변경은 PR 생성 시 **GitHub Actions CI 회귀 파이프라인**에서 `pytest -v`(단위 테스트 100% 통과)와 `scripts/verify_requirements.py`(IE F1 및 NSMC Ablation 향상 검증)가 모두 통과해야 병합합니다.

### 4.4 CI 회귀 테스트 자동화 (`.github/workflows/ci.yml`)
- **트리거**: `main`/`master` 브랜치 `push`, `pull_request`, 수동 실행(`workflow_dispatch`)
- **실행 매트릭스**: Python `3.10`, `3.11` (`ubuntu-latest`)
- **자동 검증 단계**: 의존성 설치 → `pytest -v` 회귀 테스트 → `python scripts/verify_requirements.py` 6대 요구사항 검증 → `--json` 출력 스키마 및 `all_passed == True` 단언(Assertion)

---

## 5. 단계별 마일스톤 (9-Phase Workflow)

- **Step 1**: `PLAN.md` 작성 및 환경 검증
- **Step 2**: 공개 데이터셋(KNU 감성사전, NSMC) 확보 + 도메인 사전/IE 테스트셋 생성 + `src/` 핵심 모듈 구현
- **Step 3**: `tests/test_nlp_pipeline.py` 초고속 단위 테스트 구현 및 100% 통과 검증
- **Step 4**: `scripts/generate_diagrams_matplotlib.py`로 다이어그램 PNG 생성 + `스터디.md` 작성
- **Step 5**: 엣지 케이스 보완, `REPORT.md`, `scripts/verify_requirements.py`, `README.md` 완성
- **Step 6 & 7**: 전 프로덕션 소스 코드 1차/2차 2단 주석 내재화 + `scripts/build_notebooklm_source.py` 실행(`NOTEBOOKLM_FULL_SOURCE.txt`) + `NOTEBOOKLM_GUIDE.md` 작성
- **Phase 8 & 9**: `study/핵심_코드_스터디.md` 및 `study/3개월차_주니어_완전정복_가이드.md` 작성
- **Final Audit**: 전체 테스트·평가 러너·이미지 상대경로·요구사항 체크리스트 최종 검증
