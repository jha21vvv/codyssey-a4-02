"""Fast unit & mock test suite for Rule-Based IE and Sentiment Analysis."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.cli import main as cli_main
from src.evaluator import InformationExtractionEvaluator, SentimentEvaluator
from src.info_extractor import InfoExtractor
from src.pipeline import RuleBasedNLPPipeline
from src.sentiment_analyzer import SentimentAnalyzer
from src.sentiment_lexicon import SentimentLexicon


@pytest.fixture()
def extractor() -> InfoExtractor:
    return InfoExtractor()


@pytest.fixture()
def mock_lexicon(tmp_path: Path) -> SentimentLexicon:
    """Create a tiny in-memory/temp lexicon so tests run in <0.05s without large I/O."""
    knu_data = [
        {"word": "좋다", "word_root": "좋", "polarity": "2"},
        {"word": "훌륭하다", "word_root": "훌륭", "polarity": "2"},
        {"word": "만족", "word_root": "만족", "polarity": "2"},
        {"word": "추천", "word_root": "추천", "polarity": "2"},
        {"word": "나쁘다", "word_root": "나쁘", "polarity": "-2"},
        {"word": "실망", "word_root": "실망", "polarity": "-2"},
        {"word": "불만", "word_root": "불만", "polarity": "-2"},
        {"word": "최악", "word_root": "최악", "polarity": "-2"},
        {"word": "지루하다", "word_root": "지루", "polarity": "-2"},
        {"word": "중립단어", "word_root": "중립", "polarity": "0"},
    ]
    domain_data = {
        "domain_words": {
            "갓작": 2,
            "노잼": -2,
            "불친절": -2,
            "빠른배송": 2,
            "재미없": -2,
            "재미있": 2,
        },
        "pre_negators": ["안", "못", "전혀", "별로"],
        "post_negators": ["않다", "않아", "않았", "없다", "없어", "아니다", "못하다"],
        "intensifiers": {"매우": 1.5, "정말": 1.5, "너무": 1.5, "완전": 1.6},
        "diminishers": {"조금": 0.6, "약간": 0.6},
        "double_negation_patterns": [
            {
                "pattern": "나쁘지\\s*않",
                "score": 0.8,
                "label": "이중부정(나쁘지 않다 -> 약한 긍정)",
            },
            {
                "pattern": "지루하지\\s*않",
                "score": 1.0,
                "label": "이중부정(지루하지 않다 -> 약한 긍정)",
            },
        ],
        "contrast_conjunctions": ["하지만", "그러나", "근데"],
    }
    knu_file = tmp_path / "knu.json"
    domain_file = tmp_path / "domain.json"
    knu_file.write_text(json.dumps(knu_data, ensure_ascii=False), encoding="utf-8")
    domain_file.write_text(
        json.dumps(domain_data, ensure_ascii=False), encoding="utf-8"
    )
    return SentimentLexicon(knu_path=knu_file, domain_path=domain_file)


class TestInfoExtractor:
    """Verify all 5 regex patterns, variations, normalization, and overlap defense."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("문의: user@domain.com", ["user@domain.com"]),
            (
                "이메일은 test.user+tag@sub.domain.co.kr입니다.",
                ["test.user+tag@sub.domain.co.kr"],
            ),
            ("대문자 DEV_OPS@My-Service.IO.", ["dev_ops@my-service.io"]),
            ("멘션 @hong 은 이메일이 아님", []),
        ],
    )
    def test_email_variations(
        self, extractor: InfoExtractor, text: str, expected: list[str]
    ) -> None:
        res = extractor.extract_all(text).by_type("email")
        assert [e.normalized for e in res] == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("휴대폰 010-1234-5678", ["010-1234-5678"]),
            ("서울 (02) 123-4567 및 경기 031-9876-5432", ["02-123-4567", "031-9876-5432"]),
            ("연속번호 01098765432", ["010-9876-5432"]),
            ("국제번호 +82-10-4444-5555", ["010-4444-5555"]),
            ("대표번호 1588-1234", ["1588-1234"]),
            ("주문번호 2024-0315-9999는 제외", []),
        ],
    )
    def test_phone_variations(
        self, extractor: InfoExtractor, text: str, expected: list[str]
    ) -> None:
        res = extractor.extract_all(text).by_type("phone")
        assert [e.normalized for e in res] == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("일시: 2024년 1월 15일", ["2024-01-15"]),
            ("기한: 2024/03/20, 2024-04-05", ["2024-03-20", "2024-04-05"]),
            ("점 표기 2024. 7. 9.", ["2024-07-09"]),
            ("연속 8자리 20241225", ["2024-12-25"]),
            ("영문 Jan 15, 2024", ["2024-01-15"]),
            ("윤년 2024-02-29 유효, 2023-02-29 및 2024-13-45 무효", ["2024-02-29"]),
            ("버전 v2024.1.5 제외", []),
        ],
    )
    def test_date_variations_and_validation(
        self, extractor: InfoExtractor, text: str, expected: list[str]
    ) -> None:
        res = extractor.extract_all(text).by_type("date")
        assert [e.normalized for e in res] == expected

    @pytest.mark.parametrize(
        ("text", "expected", "expected_val"),
        [
            ("가격: 10,000원", ["KRW 10000"], 10000),
            ("예산 1억 2천만원", ["KRW 120000000"], 120000000),
            ("관리비 3만 5천원", ["KRW 35000"], 35000),
            ("해외 결제 $100", ["USD 100"], 100),
            ("구독료 $1,250.50", ["USD 1250.5"], 1250.5),
            ("유로 €50", ["EUR 50"], 50),
        ],
    )
    def test_amount_variations(
        self,
        extractor: InfoExtractor,
        text: str,
        expected: list[str],
        expected_val: int | float,
    ) -> None:
        res = extractor.extract_all(text).by_type("amount")
        assert [e.normalized for e in res] == expected
        assert res[0].metadata["value"] == expected_val

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("링크 https://www.example.com/path?query=value", ["https://www.example.com/path?query=value"]),
            ("포트 http://api.domain.co.kr:8080/v1", ["http://api.domain.co.kr:8080/v1"]),
            ("스킴 생략 www.github.com/user/repo", ["https://www.github.com/user/repo"]),
            ("조사 결합 https://news.naver.com/2024-01-15/article에서 확인", ["https://news.naver.com/2024-01-15/article"]),
            ("파일명 report.py 제외", []),
        ],
    )
    def test_url_variations(
        self, extractor: InfoExtractor, text: str, expected: list[str]
    ) -> None:
        res = extractor.extract_all(text).by_type("url")
        assert [e.normalized for e in res] == expected

    def test_overlap_masking_url_contains_date_and_email_not_url(
        self, extractor: InfoExtractor
    ) -> None:
        text = "링크 https://news.example.com/2024-01-15/item 문의 user@example.com"
        res = extractor.extract_all(text)
        assert len(res.by_type("url")) == 1
        assert len(res.by_type("email")) == 1
        # Date inside URL path must be masked by URL priority
        assert len(res.by_type("date")) == 0

    def test_empty_and_none_inputs(self, extractor: InfoExtractor) -> None:
        assert extractor.extract_all("").entities == []
        assert extractor.extract_all(None).entities == []


class TestSentimentAnalyzer:
    """Verify lexicon lookup, negation, intensifiers, double negation, and contrast."""

    def test_positive_and_negative_base(self, mock_lexicon: SentimentLexicon) -> None:
        analyzer = SentimentAnalyzer(lexicon=mock_lexicon)
        pos = analyzer.analyze("이 제품은 정말 만족스럽고 갓작입니다")
        neg = analyzer.analyze("서비스가 불친절하고 노잼이라 실망했습니다")
        assert pos.label == "positive"
        assert pos.score > 0
        assert neg.label == "negative"
        assert neg.score < 0

    def test_negation_reversal_pre_and_post(self, mock_lexicon: SentimentLexicon) -> None:
        analyzer = SentimentAnalyzer(lexicon=mock_lexicon)
        post_neg = analyzer.analyze("품질이 좋지 않다")
        pre_neg = analyzer.analyze("전혀 안 좋다")
        assert post_neg.label == "negative"
        assert post_neg.score < 0
        assert pre_neg.label == "negative"
        assert pre_neg.score < 0

    def test_intensifier_and_diminisher(self, mock_lexicon: SentimentLexicon) -> None:
        analyzer = SentimentAnalyzer(lexicon=mock_lexicon)
        base = analyzer.analyze("좋다")
        intense = analyzer.analyze("매우 좋다")
        diminish = analyzer.analyze("조금 좋다")
        assert intense.score > base.score > diminish.score > 0

    def test_double_negation_single_pattern(self, mock_lexicon: SentimentLexicon) -> None:
        analyzer = SentimentAnalyzer(lexicon=mock_lexicon)
        res = analyzer.analyze("생각보다 나쁘지 않았고 지루하지 않았다")
        assert res.label == "positive"
        assert res.score > 0
        assert any("이중부정" in rule for rule in res.applied_rules)

    def test_contrast_conjunction_emphasis(self, mock_lexicon: SentimentLexicon) -> None:
        analyzer = SentimentAnalyzer(lexicon=mock_lexicon)
        res = analyzer.analyze("배송은 만족 하지만 제품이 최악")
        assert res.label == "negative"
        assert res.score < 0
        assert any("역접강조" in rule for rule in res.applied_rules)

    def test_rule_toggles_baseline_vs_full(self, mock_lexicon: SentimentLexicon) -> None:
        base_analyzer = SentimentAnalyzer(
            lexicon=mock_lexicon,
            use_negation=False,
            use_intensifier=False,
            use_double_negation=False,
            use_contrast=False,
        )
        full_analyzer = SentimentAnalyzer(lexicon=mock_lexicon)
        sentence = "서비스가 좋지 않다"
        assert base_analyzer.analyze(sentence).label == "positive"
        assert full_analyzer.analyze(sentence).label == "negative"

    def test_empty_and_none_sentiment(self, mock_lexicon: SentimentLexicon) -> None:
        analyzer = SentimentAnalyzer(lexicon=mock_lexicon)
        assert analyzer.analyze("").label == "neutral"
        assert analyzer.analyze("   ").label == "neutral"
        assert analyzer.analyze(None).label == "neutral"


class TestPipelineAndCLI:
    """Verify integrated customer inquiry pipeline, evaluators, and CLI."""

    def test_integrated_customer_inquiry_pipeline(
        self, mock_lexicon: SentimentLexicon
    ) -> None:
        pipeline = RuleBasedNLPPipeline(
            extractor=InfoExtractor(),
            analyzer=SentimentAnalyzer(lexicon=mock_lexicon),
        )
        inquiry = (
            "2024년 3월 15일에 결제한 50,000원 상품이 불친절하고 최악입니다. "
            "환불 안내는 hong@test.co.kr 또는 010-1234-5678, https://shop.kr/cs 로 주세요."
        )
        res = pipeline.process(inquiry)
        data = res.to_dict()
        assert data["extraction"]["summary"]["date"] == ["2024-03-15"]
        assert data["extraction"]["summary"]["amount"] == ["KRW 50000"]
        assert data["extraction"]["summary"]["email"] == ["hong@test.co.kr"]
        assert data["extraction"]["summary"]["phone"] == ["010-1234-5678"]
        assert data["extraction"]["summary"]["url"] == ["https://shop.kr/cs"]
        assert data["sentiment"]["label"] == "negative"

    def test_mocked_ie_evaluator(self, tmp_path: Path) -> None:
        sample_file = tmp_path / "ie_sample.json"
        sample_file.write_text(
            json.dumps(
                [
                    {
                        "id": "T1",
                        "category": "email",
                        "text": "메일: a@b.com",
                        "expected": [{"entity_type": "email", "normalized": "a@b.com"}],
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        report = InformationExtractionEvaluator().evaluate_dataset(sample_file)
        assert report["overall"]["precision"] == 1.0
        assert report["overall"]["recall"] == 1.0

    def test_mocked_sentiment_evaluator(
        self, tmp_path: Path, mock_lexicon: SentimentLexicon
    ) -> None:
        tsv_file = tmp_path / "nsmc_mock.tsv"
        tsv_file.write_text(
            "id\tdocument\tlabel\n"
            "1\t매우 좋고 갓작입니다\t1\n"
            "2\t좋지 않다 정말 실망\t0\n",
            encoding="utf-8",
        )
        report = SentimentEvaluator(lexicon=mock_lexicon).evaluate_ablation(tsv_file)
        full = [r for r in report["ablation"] if r["config_name"] == "full_rules"][0]
        assert full["accuracy"] == 1.0

    def test_cli_extract_and_pipeline(
        self, capsys: pytest.CaptureFixture[str], mock_lexicon: SentimentLexicon
    ) -> None:
        code = cli_main(["extract", "연락처 010-1111-2222"])
        assert code == 0
        out = json.loads(capsys.readouterr().out)
        assert out["summary"]["phone"] == ["010-1111-2222"]

        with patch("src.cli.RuleBasedNLPPipeline") as mock_pipe_cls:
            mock_pipe_cls.return_value = RuleBasedNLPPipeline(
                extractor=InfoExtractor(),
                analyzer=SentimentAnalyzer(lexicon=mock_lexicon),
            )
            code2 = cli_main(["pipeline", "정말 좋다 10,000원"])
            assert code2 == 0
            out2 = json.loads(capsys.readouterr().out)
            assert out2["sentiment"]["label"] == "positive"
            assert out2["extraction"]["summary"]["amount"] == ["KRW 10000"]
