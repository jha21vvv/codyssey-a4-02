# 🎙️ Google NotebookLM 학습 & 팟캐스트 기획 가이드 (`NOTEBOOKLM_GUIDE.md`)

> ## ✅ [필수] Google NotebookLM 업로드 추천 소스 파일 체크리스트
> 아래 5개 파일을 NotebookLM의 새 노트북에 소스로 업로드하세요. (`.py` 확장자는 NotebookLM이 직접 지원하지 않으므로, 순수 소스 코드가 통합된 `NOTEBOOKLM_FULL_SOURCE.txt`를 업로드합니다.)
>
> - [ ] `NOTEBOOKLM_FULL_SOURCE.txt` — **핵심 프로덕션 소스 코드 8개 파일 통합본** (1차·2차 2단 주석 포함, 테스트 코드 제외)
> - [ ] `스터디.md` — **원본 과제 전문 + 1:1 요구사항 체크리스트 + 다이어그램 3개월 차 해설**
> - [ ] `REPORT.md` — **IE(60문장) & NSMC(500건) 정량 벤치마크 + 실패/오분류 사례 심층 분석**
> - [ ] `study/핵심_코드_스터디.md` — **핵심 코드 8선 단어분해·일상비유 학습서**
> - [ ] `study/3개월차_주니어_완전정복_가이드.md` — **전문용어 선정의·차트 선해독·Q&A 완전해설서**
>
> 💡 *소스 코드를 수정한 뒤에는 `python scripts/build_notebooklm_source.py`를 실행해 `NOTEBOOKLM_FULL_SOURCE.txt`를 즉시 최신화할 수 있습니다.*

---

## 1. 팟캐스트 호스트 2인 설정 & 대화 배경 스토리

- **호스트 A (시니어 NLP 아키텍트)**: 실무에서 고객 문의 파이프라인과 검색 엔진을 수년간 운영한 베테랑. "정규표현식의 칼같은 정밀도와 유지보수 지옥 사이의 균형"을 꿰뚫고 있음.
- **호스트 B (3개월 차 주니어 멘토 / 호기심 많은 학습자)**: 직전 미션(TF-IDF + 코사인 유사도)을 막 끝낸 뒤, "왜 이번엔 통계가 아니라 규칙으로 돌아왔죠? 규칙만으로 인간 언어를 다 정의할 수 있나요?"라고 날카로운 질문을 던짐.

### 대화 유도 핵심 질문 리스트
1. *"TF-IDF로도 문서를 분류할 수 있는데, 왜 이메일·전화번호·금액 추출에는 정규표현식을 써야 하나요?"*
2. *"URL 안에 날짜(`2024-01-15`)가 들어있으면 두 스캐너가 싸우지 않나요? 우선순위 스팬 마스킹(Span Masking)은 어떻게 교통정리를 하나요?"*
3. *"`1억 2천만원`을 숫자 `120000000`으로 바꾸는 로직에서 `'2천만'`이 왜 함정이었고, 어떻게 해결했나요?"*
4. *"감성 분석에서 `'좋지 않다'`의 1글자 어간 `'좋'`이 처음에 왜 탈락했고, `'나쁘지 않다'` 이중부정은 왜 일반 부정어보다 먼저 처리해야 하나요?"*
5. *"NSMC 500건에서 전체 정확도는 49.8%인데 분류된 338건만 보면 73.7%인 이유는 무엇이며, 반어/비꼼(`초딩여자애들 보여주세요..좋아할듯;`)이 던지는 교훈은?"*

---

## 2. 핵심 기술적 결정 3가지 & 일상 비유 모음

1. **Zero-Dependency 순수 파이썬 표준 라이브러리 설계**
   - *비유*: 무거운 공장 기계(JVM/KoNLPy)를 설치하다 에러로 하루를 날리는 대신, 어느 집 주방에나 있는 기본 칼과 도마(`re`, `json`, `datetime`)만으로 프로급 요리를 완성하는 전략.
2. **우선순위 스팬 마스킹 (`URL → Email → Date → Amount → Phone`)**
   - *비유*: 카페 창가 명당(URL 구간)에 1순위 손님이 먼저 형광펜 예약석 스티커를 붙이면, 3순위 손님(날짜)이 그 자리를 중복 점유하지 않고 비켜가는 규칙.
3. **이중부정 선탐지 후 공백 마스킹 (`나쁘지 않다 → +0.8`)**
   - *비유*: "나쁘지 않다"를 단순히 마이너스×마이너스=플러스(+2.0, 극찬)로 계산하면 과장이 됩니다. 채점관이 먼저 "이중부정 전용 도장(+0.8, 약한 긍정)"을 찍고 그 자리를 지워버려 이중 채점을 막습니다.

---

## 3. 3개월 차 주니어가 반드시 깨달아야 할 청취 포인트 3가지

1. **정밀도(Precision) vs 재현율(Recall)의 트레이드오프**: `naver.com`처럼 스킴 없는 URL을 잡으려다 `report.py`까지 잡히면 정밀도가 무너집니다. 규칙 기반 NLP는 "어디까지를 보수적으로 잡을 것인가"의 설계 싸움입니다.
2. **단위 테스트가 진짜 버그를 잡는 순간**: `IE-E07`(이메일 끝 마침표), `IE-A02`(`1억 2천만원`), `"좋지 않다"`(1음절 어간 탈락) 모두 자동화 평가와 단위 테스트가 즉시 잡아낸 실전 버그입니다.
3. **하이브리드(Hybrid) 엔지니어링 감각**: 정형 정보(연락처·날짜·금액)는 규칙이 압도적으로 강하고(98.25% 정밀도), 반어·은어·문맥 감성은 통계/딥러닝이 필요합니다. 두 무기를 섞어 쓰는 것이 시니어의 해법입니다.

---

## 4. NotebookLM Customize Audio Overview 전용 프롬프트

### 🇰🇷 한국어 전용 프롬프트 (그대로 복사하여 붙여넣기)
```text
이 팟캐스트는 코딩 3개월 차 주니어 개발자가 이동 중에 귀로 들으며 '규칙 기반 정보 추출(정규표현식)과 감성 사전 기반 감성 분석' 프로젝트를 완벽히 이해할 수 있도록 돕는 딥다이브 오디오 가이드입니다.
두 호스트(시니어 NLP 아키텍트와 호기심 많은 주니어 멘토)가 아래 흐름으로 재미있고 명쾌하게 대화해 주세요:
1. 통계 기반(TF-IDF)과 규칙 기반(정규표현식+감성사전)의 결정적 차이점
2. 5대 패턴(이메일·전화번호·날짜·금액·URL) 추출과 '우선순위 스팬 마스킹(형광펜 예약석)' 비유
3. 개발 중 단위 테스트로 잡아낸 3대 실전 버그(이메일 말미 마침표, 1억 2천만원 연속 단위, '좋지 않다' 1음절 어간 탈락)
4. KNU 감성사전(14,854) + 도메인 사전(60)에 부정어·강조어·이중부정 규칙을 붙였을 때 NSMC 500건 성능이 48.0%→49.8%로 오른 이유와, 32.4%의 중립(OOV) 및 반어/비꼼 오분류 사례가 보여주는 "규칙으로 언어를 정의할 수 있는가?"에 대한 결론.
전문용어가 나올 때마다 반드시 쉬운 일상 비유와 구체적 숫자로 먼저 풀어 설명해 주세요.
```

### 🇺🇸 English Prompt (Copy & Paste into NotebookLM)
```text
Create an engaging, deep-dive audio overview tailored for a 3-month junior developer learning Rule-Based NLP (Regex Information Extraction & Lexicon-Based Sentiment Analysis).
Have the two hosts (a pragmatic Senior NLP Architect and a curious Junior Mentor) cover:
1. Why rule-based methods shine over statistical TF-IDF for structured extraction (emails, phones, dates, Korean/foreign monetary amounts, URLs), achieving 98.25% precision across 60 test sentences.
2. How Priority Span Masking (URL -> Email -> Date -> Amount -> Phone) prevents overlap collisions like dates inside URL paths.
3. Three concrete bugs caught by unit tests and benchmarks: trailing sentence periods after emails, consecutive Korean currency units ('1억 2천만원'), and 1-syllable Korean adjective stems ('좋지 않다').
4. How adding negation, intensifiers, double-negation masking, and contrast conjunctions improved NSMC 500-review accuracy from 48.0% to 49.8% (73.7% on non-neutral reviews), and why the remaining 32.4% OOV/neutral cases and sarcasm errors answer the core question: "Can rules define human language?"
Always explain technical terms with everyday analogies and concrete numerical examples.
```
