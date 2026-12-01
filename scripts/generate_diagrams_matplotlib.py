"""Generate 5 high-resolution Matplotlib architecture & benchmark diagrams in diagrams/."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluator import InformationExtractionEvaluator, SentimentEvaluator  # noqa: E402

DIAGRAMS_DIR = ROOT_DIR / "diagrams"


def _setup_korean_font() -> None:
    """Configure Korean-compatible font (Malgun Gothic on Windows) and clean styling."""
    matplotlib.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 160


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#E8F1FA",
    edgecolor: str = "#2B6CB0",
    title_color: str = "#1A365D",
) -> None:
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#2D3748",
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=title_color,
        )


def _draw_arrow(
    ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#4A5568"
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.4", lw=1.8, color=color),
    )


def generate_01_system_architecture() -> Path:
    """Diagram 1: End-to-End Rule-Based NLP Pipeline Architecture."""
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(
        0.5,
        0.95,
        "규칙 기반 정보 추출 및 감성 분석 통합 파이프라인 아키텍처",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#1A202C",
    )

    # Input
    _draw_box(
        ax, 0.03, 0.42, 0.17, 0.22,
        "비정형 텍스트 입력",
        "고객 문의 / 영화 리뷰\n(CLI · Pipeline API)",
        facecolor="#EDF2F7", edgecolor="#4A5568", title_color="#1A202C",
    )

    # Branch 1: InfoExtractor
    _draw_box(
        ax, 0.27, 0.58, 0.31, 0.28,
        "① 정규표현식 정보 추출 엔진\n(src/info_extractor.py)",
        "URL → 이메일 → 날짜 → 금액 → 전화번호\n우선순위 스팬 마스킹 + 표준 형식 정규화",
        facecolor="#EBF8FF", edgecolor="#3182CE", title_color="#2A4365",
    )

    # Branch 2: SentimentAnalyzer
    _draw_box(
        ax, 0.27, 0.16, 0.31, 0.30,
        "② 감성 사전 기반 분석 엔진\n(src/sentiment_analyzer.py)",
        "KNU 감성사전(14,854) + 도메인 사전(60)\n이중부정 · 강조어 · 부정어 · 역접 규칙",
        facecolor="#FFF5F5", edgecolor="#E53E3E", title_color="#742A2A",
    )

    # Data Sources
    _draw_box(
        ax, 0.27, 0.02, 0.31, 0.09,
        "외부/도메인 사전 (data/*.json)",
        "SentiWord_info.json + domain_lexicon.json",
        facecolor="#FEFCBF", edgecolor="#D69E2E", title_color="#744210",
    )

    # Pipeline Combiner
    _draw_box(
        ax, 0.65, 0.38, 0.15, 0.28,
        "통합 파이프라인",
        "RuleBasedNLP\nPipeline\n(src/pipeline.py)",
        facecolor="#E6FFFA", edgecolor="#319795", title_color="#234E52",
    )

    # Output & Evaluator
    _draw_box(
        ax, 0.84, 0.56, 0.14, 0.24,
        "구조화 JSON",
        "엔티티 5종 +\n감성 점수/라벨",
        facecolor="#F0FFF4", edgecolor="#38A169", title_color="#22543D",
    )
    _draw_box(
        ax, 0.84, 0.20, 0.14, 0.24,
        "정량 평가기",
        "IE(60문장) P/R/F1\nNSMC(500건) Acc/F1",
        facecolor="#FAF5FF", edgecolor="#805AD5", title_color="#44337A",
    )

    _draw_arrow(ax, 0.20, 0.56, 0.27, 0.72, "#3182CE")
    _draw_arrow(ax, 0.20, 0.48, 0.27, 0.31, "#E53E3E")
    _draw_arrow(ax, 0.425, 0.11, 0.425, 0.16, "#D69E2E")
    _draw_arrow(ax, 0.58, 0.72, 0.65, 0.56, "#3182CE")
    _draw_arrow(ax, 0.58, 0.31, 0.65, 0.48, "#E53E3E")
    _draw_arrow(ax, 0.80, 0.56, 0.84, 0.68, "#38A169")
    _draw_arrow(ax, 0.80, 0.46, 0.84, 0.32, "#805AD5")

    out = DIAGRAMS_DIR / "01_system_architecture.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_02_ie_priority_span_masking() -> Path:
    """Diagram 2: Priority Span Masking preventing Regex Overlap Collisions."""
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(
        0.5,
        0.93,
        "정규표현식 겹침(Overlap) 충돌 방어: 우선순위 스팬 마스킹(Span Masking)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#1A202C",
    )

    # Sample sentence banner
    _draw_box(
        ax, 0.05, 0.72, 0.90, 0.13,
        "입력 문장 예시:  \"기사 링크 https://news.naver.com/2024-01-15/article 문의 user@naver.com\"",
        "문제 상황: URL 내부의 '2024-01-15'가 날짜로 중복 추출되거나, 이메일의 'naver.com'이 URL로 오탐지될 위험",
        facecolor="#EDF2F7", edgecolor="#4A5568", title_color="#1A202C",
    )

    # Priority order boxes
    steps = [
        ("1순위: URL", "https://news.naver.com\n/2024-01-15/article", "#EBF8FF", "#3182CE"),
        ("2순위: 이메일", "user@naver.com\n(URL 구간 제외)", "#F0FFF4", "#38A169"),
        ("3순위: 날짜", "2024-01-15 스킵!\n(이미 URL이 점유)", "#FFF5F5", "#E53E3E"),
        ("4순위: 금액", "미점유 구간에서\n원화/외화 탐색", "#FEFCBF", "#D69E2E"),
        ("5순위: 전화번호", "미점유 구간에서\n연락처 탐색", "#FAF5FF", "#805AD5"),
    ]
    x_pos = 0.04
    for idx, (title, sub, fc, ec) in enumerate(steps):
        _draw_box(ax, x_pos, 0.36, 0.165, 0.24, title, sub, facecolor=fc, edgecolor=ec)
        if idx < len(steps) - 1:
            _draw_arrow(ax, x_pos + 0.165, 0.48, x_pos + 0.19, 0.48, "#4A5568")
        x_pos += 0.19

    # Final clean output
    _draw_box(
        ax, 0.12, 0.08, 0.76, 0.16,
        "최종 추출 결과 (중복/오탐 0건)",
        "URL = ['https://news.naver.com/2024-01-15/article']   |   Email = ['user@naver.com']   |   Date = []",
        facecolor="#E6FFFA", edgecolor="#2C7A7B", title_color="#234E52",
    )
    _draw_arrow(ax, 0.50, 0.36, 0.50, 0.24, "#2C7A7B")

    out = DIAGRAMS_DIR / "02_ie_priority_span_masking.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_03_ie_performance_benchmark(ie_report: dict) -> Path:
    """Diagram 3: Real IE Precision / Recall / F1 grouped bar chart."""
    rows = ie_report["per_pattern"] + [ie_report["overall"]]
    labels = ["이메일\n(email)", "전화번호\n(phone)", "날짜\n(date)", "금액\n(amount)", "URL\n(url)", "전체 평균\n(Micro)"]
    precisions = [r["precision"] * 100 for r in rows]
    recalls = [r["recall"] * 100 for r in rows]
    f1s = [r["f1"] * 100 for r in rows]

    x = list(range(len(labels)))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.4))
    b1 = ax.bar([i - width for i in x], precisions, width, label="정밀도 (Precision)", color="#3182CE")
    b2 = ax.bar(x, recalls, width, label="재현율 (Recall)", color="#DD6B20")
    b3 = ax.bar([i + width for i in x], f1s, width, label="F1 점수 (F1-Score)", color="#38A169")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax.set_title(
        f"정규표현식 정보 추출 패턴별 성능 평가 (총 {ie_report['total_sentences']}문장)",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("점수 (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, fontsize=10)

    out = DIAGRAMS_DIR / "03_ie_performance_benchmark.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_04_sentiment_rule_pipeline() -> Path:
    """Diagram 4: Sentiment Scoring Rule Pipeline with Concrete Numeric Examples."""
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(
        0.5,
        0.94,
        "감성 사전 점수 계산 및 언어 규칙 적용 파이프라인 (구체적 수치 예시)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#1A202C",
    )

    # Top row: Example 1 ("매우 좋지 않다")
    ax.text(0.03, 0.82, "예시 A: \"품질이 매우 좋지 않다\" (강조어 + 후위부정 조합)", fontsize=10.5, fontweight="bold", color="#2B6CB0")
    ex1 = [
        ("1. 토큰화/어간", "'좋지' → '좋다'\n사전 기본점수: +2.0", "#EBF8FF", "#3182CE"),
        ("2. 강조어 가중치", "앞 토큰 '매우'(×1.5)\n+2.0 × 1.5 = +3.0", "#FEFCBF", "#D69E2E"),
        ("3. 후위부정 반전", "뒤 토큰 '않다'(×-1)\n+3.0 × (-1) = -3.0", "#FFF5F5", "#E53E3E"),
        ("4. 최종 판정", "총점 -3.0 < 0\n→ 부정 (negative)", "#FED7D7", "#C53030"),
    ]
    x = 0.03
    for idx, (t, s, fc, ec) in enumerate(ex1):
        _draw_box(ax, x, 0.56, 0.21, 0.21, t, s, facecolor=fc, edgecolor=ec)
        if idx < len(ex1) - 1:
            _draw_arrow(ax, x + 0.21, 0.665, x + 0.245, 0.665, "#4A5568")
        x += 0.245

    # Bottom row: Example 2 ("나쁘지 않았다")
    ax.text(0.03, 0.44, "예시 B: \"생각보다 나쁘지 않았다\" (이중부정 단일 패턴 우선 처리)", fontsize=10.5, fontweight="bold", color="#2F855A")
    ex2 = [
        ("1. 이중부정 탐지", "'나쁘지 않' 정규식 선탐지\n(단순 반전 +2.0 방지)", "#E6FFFA", "#319795"),
        ("2. 완화된 점수 부여", "이중부정 규칙 점수\n+0.8 (약한 긍정) 부여", "#F0FFF4", "#38A169"),
        ("3. 구간 마스킹", "해당 구간 공백 치환\n(중복 채점 원천 차단)", "#EDF2F7", "#4A5568"),
        ("4. 최종 판정", "총점 +0.8 > 0\n→ 약한 긍정 (positive)", "#C6F6D5", "#2F855A"),
    ]
    x = 0.03
    for idx, (t, s, fc, ec) in enumerate(ex2):
        _draw_box(ax, x, 0.16, 0.21, 0.21, t, s, facecolor=fc, edgecolor=ec)
        if idx < len(ex2) - 1:
            _draw_arrow(ax, x + 0.21, 0.265, x + 0.245, 0.265, "#4A5568")
        x += 0.245

    out = DIAGRAMS_DIR / "04_sentiment_rule_pipeline.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_05_sentiment_ablation_chart(sa_report: dict) -> Path:
    """Diagram 5: NSMC 500-sample Rule Ablation Comparison Chart."""
    ablation = sa_report["ablation"]
    name_map = {
        "baseline_lexicon_only": "기본 사전만\n(Baseline)",
        "with_intensifier": "+ 강조어/약화어\n(+Intensifier)",
        "with_negation": "+ 부정어 반전\n(+Negation)",
        "full_rules": "전체 규칙 적용\n(Full Rules)",
    }
    order = ["baseline_lexicon_only", "with_intensifier", "with_negation", "full_rules"]
    ordered = [next(r for r in ablation if r["config_name"] == k) for k in order]

    labels = [name_map[r["config_name"]] for r in ordered]
    accs = [r["accuracy"] * 100 for r in ordered]
    f1s = [r["f1"] * 100 for r in ordered]
    neutrals = [r["neutral_count"] for r in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # Left panel: Accuracy & F1
    x = list(range(len(labels)))
    w = 0.34
    b1 = ax1.bar([i - w / 2 for i in x], accs, w, label="정확도 (Accuracy)", color="#3182CE")
    b2 = ax1.bar([i + w / 2 for i in x], f1s, w, label="F1 점수 (F1-Score)", color="#38A169")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.4,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )
    ax1.set_title("규칙 적용 전후 성능 비교 (NSMC 500건)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("성능 (%)", fontsize=10.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylim(42, 56)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=9.5)

    # Right panel: Breakdown of Full Rules predictions (Correct vs Wrong vs Neutral/OOV)
    full = ordered[-1]
    correct_cnt = full["correct"]
    neutral_cnt = full["neutral_count"]
    wrong_polarity_cnt = full["total"] - correct_cnt - neutral_cnt

    cats = ["정분류\n(Correct)", "극성 오분류\n(Wrong Polarity)", "사전 미매칭/중립\n(Neutral / OOV)"]
    vals = [correct_cnt, wrong_polarity_cnt, neutral_cnt]
    colors = ["#38A169", "#E53E3E", "#A0AEC0"]
    bars2 = ax2.bar(cats, vals, color=colors, width=0.52)
    for bar in bars2:
        h = bar.get_height()
        pct = h / full["total"] * 100
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 4,
            f"{int(h)}건\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_title("전체 규칙(Full Rules) 500건 판정 분포", fontsize=12, fontweight="bold")
    ax2.set_ylabel("리뷰 수 (건)", fontsize=10.5)
    ax2.set_ylim(0, 310)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        "감성 분석 규칙 효과 및 규칙 기반 접근법의 OOV 한계 분석",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out = DIAGRAMS_DIR / "05_sentiment_ablation_chart.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    _setup_korean_font()
    DIAGRAMS_DIR.mkdir(parents=True, exist_ok=True)

    ie_report = InformationExtractionEvaluator().evaluate_dataset()
    sa_report = SentimentEvaluator().evaluate_ablation()

    files = [
        generate_01_system_architecture(),
        generate_02_ie_priority_span_masking(),
        generate_03_ie_performance_benchmark(ie_report),
        generate_04_sentiment_rule_pipeline(),
        generate_05_sentiment_ablation_chart(sa_report),
    ]
    for f in files:
        print(f"Generated diagram: {f}")


if __name__ == "__main__":
    main()
