"""
Лабораторна робота №3 — Оцінка якості даних
Варіант 3: MSFT, VOD.L, ACF.AX, TUA.AX
"""

import warnings
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

from data_degrader import CRITERIA, DataDegrader
from data_quality_assessor import DataQualityAssessor, get_series

warnings.filterwarnings("ignore")

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TICKERS = ["MSFT", "VOD.L", "ACF.AX", "TUA.AX"]
STUDY_TICKER = "MSFT"
STUDY_CRITERION = "accuracy"
DEGRADATION_LEVELS = [0.1, 0.3, 0.5]
OUTPUT_DIR = Path(__file__).resolve().parent

END_DATE = datetime.now()
START_DATE = END_DATE - timedelta(days=5 * 365)


def download_data(tickers: list[str], start: datetime, end: datetime) -> dict[str, pd.DataFrame]:
    data = {}
    print("=== ЗАВАНТАЖЕННЯ ДАНИХ ===\n")
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start, end=end, progress=False)
            if not df.empty:
                data[ticker] = df
                print(f"  {ticker}: {len(df)} днів даних")
            else:
                print(f"  {ticker}: дані відсутні")
        except Exception as exc:
            print(f"  {ticker}: помилка — {exc}")
    return data


def print_usage_decisions(report: pd.DataFrame) -> None:
    print("\n=== РІШЕННЯ ПРО ВИКОРИСТАННЯ (первинні дані) ===\n")
    criteria_cols = [c.capitalize() for c in CRITERIA]
    for ticker, row in report.iterrows():
        if row["Overall"] >= 0.7:
            print(f"  {ticker}: МОЖНА використовувати (оцінка: {row['Overall']:.1%})")
        elif row["Overall"] >= 0.5:
            weak = [c for c in criteria_cols if row[c] < 0.7]
            print(f"  {ticker}: З ОБЕРЕЖНІСТЮ (оцінка: {row['Overall']:.1%})")
            print(f"    Проблеми: {weak}")
        else:
            print(f"  {ticker}: НЕ ВИКОРИСТОВУВАТИ (оцінка: {row['Overall']:.1%})")


def task1_baseline_quality(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Завдання 1: оцінка якості первинних даних."""
    print("\n" + "=" * 60)
    print("ЗАВДАННЯ 1: Оцінка якості первинних даних")
    print("=" * 60)

    assessor = DataQualityAssessor(data)
    report = assessor.comprehensive_report()
    print("\n=== ЗВЕДЕНИЙ ЗВІТ ПРО ЯКІСТЬ ===\n")
    print(report.round(3).to_string())
    assessor.detailed_report(STUDY_TICKER)
    assessor.visualize_quality(str(OUTPUT_DIR / "task1_quality_matrix.png"))
    report.to_csv(OUTPUT_DIR / "task1_baseline_report.csv")
    print_usage_decisions(report)
    return report


def task2_degradation_api_demo(data: dict[str, pd.DataFrame], ticker: str) -> None:
    """Завдання 2: демонстрація API штучного погіршення."""
    print("\n" + "=" * 60)
    print("ЗАВДАННЯ 2: API штучного погіршення якості")
    print("=" * 60)

    degrader = DataDegrader()
    print("\n  Приклад вибору одного критерію:")
    print("    degraded = degrader.degrade(df, 'accuracy', level=0.3)")

    single = degrader.degrade(data[ticker], "accuracy", 0.2)
    print(f"    {ticker}: {len(data[ticker])} -> {len(single)} рядків після accuracy(0.2)")

    print("\n  Приклад комплексного випадкового впливу:")
    print("    degraded, criteria = degrader.degrade_composite(df, level=0.3)")

    composite, criteria = degrader.degrade_composite(data[ticker], 0.3, seed=7)
    print(f"    {ticker}: випадкові критерії = {criteria}")
    print(f"    Рядків після комплексного погіршення: {len(composite)}")


def task3_per_criterion_degradation(
    data: dict[str, pd.DataFrame],
    ticker: str,
    level: float = 0.3,
) -> pd.DataFrame:
    """Завдання 3: окреме погіршення за кожним критерієм."""
    print("\n" + "=" * 60)
    print(f"ЗАВДАННЯ 3: Погіршення за кожним критерієм ({ticker}, рівень={level})")
    print("=" * 60)

    degrader = DataDegrader()
    baseline = DataQualityAssessor({ticker: data[ticker]}).comprehensive_report()
    baseline_overall = baseline.loc[ticker, "Overall"]

    rows = []
    for criterion in CRITERIA:
        degraded_df = degrader.degrade(data[ticker], criterion, level)
        assessor = DataQualityAssessor({ticker: degraded_df})
        report = assessor.comprehensive_report()
        row = report.loc[ticker].to_dict()
        row["Criterion_Degraded"] = criterion
        row["Baseline_Overall"] = baseline_overall
        row["Delta_Overall"] = row["Overall"] - baseline_overall
        row["Delta_" + criterion.capitalize()] = (
            row[criterion.capitalize()] - baseline.loc[ticker, criterion.capitalize()]
        )
        rows.append(row)

        print(
            f"\n  {criterion}: Overall {baseline_overall:.3f} → {row['Overall']:.3f} "
            f"(Δ {row['Delta_Overall']:+.3f})"
        )

    comparison = pd.DataFrame(rows).set_index("Criterion_Degraded")
    comparison.to_csv(OUTPUT_DIR / f"task3_per_criterion_{ticker.replace('.', '_')}.csv")
    return comparison


def task4_composite_degradation(
    data: dict[str, pd.DataFrame],
    ticker: str,
    level: float = 0.3,
) -> pd.DataFrame:
    """Завдання 4: комплексне випадкове погіршення."""
    print("\n" + "=" * 60)
    print(f"ЗАВДАННЯ 4: Комплексне погіршення ({ticker}, рівень={level})")
    print("=" * 60)

    degrader = DataDegrader(seed=42)
    baseline_assessor = DataQualityAssessor({ticker: data[ticker]})
    baseline = baseline_assessor.comprehensive_report()

    degraded_df, used_criteria = degrader.degrade_composite(data[ticker], level)
    degraded_assessor = DataQualityAssessor({ticker: degraded_df})
    degraded = degraded_assessor.comprehensive_report()

    print(f"\n  Застосовані критерії: {used_criteria}")
    print(f"  Overall: {baseline.loc[ticker, 'Overall']:.3f} → {degraded.loc[ticker, 'Overall']:.3f}")

    numeric_cols = [c.capitalize() for c in CRITERIA] + ["Overall"]
    comparison = pd.DataFrame(
        {
            "Baseline": baseline.loc[ticker, numeric_cols],
            "Degraded": degraded.loc[ticker, numeric_cols],
            "Delta": degraded.loc[ticker, numeric_cols] - baseline.loc[ticker, numeric_cols],
        }
    )
    comparison.to_csv(OUTPUT_DIR / f"task4_composite_{ticker.replace('.', '_')}.csv")
    (OUTPUT_DIR / f"task4_composite_{ticker.replace('.', '_')}_criteria.txt").write_text(
        ", ".join(used_criteria), encoding="utf-8"
    )

    degraded_assessor.visualize_quality(str(OUTPUT_DIR / f"task4_composite_{ticker.replace('.', '_')}.png"))
    return comparison


def task5_degradation_levels(
    data: dict[str, pd.DataFrame],
    ticker: str,
    criterion: str,
    levels: list[float],
) -> pd.DataFrame:
    """Завдання 5: залежність рівня погіршення від оцінки якості."""
    print("\n" + "=" * 60)
    print(f"ЗАВДАННЯ 5: Рівні погіршення ({ticker}, {criterion})")
    print("=" * 60)

    degrader = DataDegrader()
    baseline_assessor = DataQualityAssessor({ticker: data[ticker]})
    baseline_score = baseline_assessor.get_criterion_score(ticker, criterion)
    baseline_overall = baseline_assessor.comprehensive_report().loc[ticker, "Overall"]

    rows = []
    for level in levels:
        degraded_df = degrader.degrade(data[ticker], criterion, level)
        assessor = DataQualityAssessor({ticker: degraded_df})
        criterion_score = assessor.get_criterion_score(ticker, criterion)
        overall = assessor.comprehensive_report().loc[ticker, "Overall"]
        rows.append(
            {
                "Level": level,
                f"{criterion.capitalize()}_Score": criterion_score,
                "Overall_Score": overall,
                "Delta_Criterion": criterion_score - baseline_score,
                "Delta_Overall": overall - baseline_overall,
            }
        )
        print(
            f"  рівень {level}: {criterion}={criterion_score:.3f} "
            f"(база {baseline_score:.3f}), Overall={overall:.3f}"
        )

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / f"task5_levels_{ticker.replace('.', '_')}_{criterion}.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(result["Level"], result[f"{criterion.capitalize()}_Score"], "o-", label=criterion.capitalize(), linewidth=2)
    ax.plot(result["Level"], result["Overall_Score"], "s--", label="Overall", linewidth=2)
    ax.axhline(0.7, color="green", linestyle=":", label="Поріг придатності (0.7)")
    ax.axhline(0.5, color="red", linestyle=":", label="Критичний поріг (0.5)")
    ax.set_xlabel("Рівень погіршення")
    ax.set_ylabel("Оцінка якості (0-1)")
    ax.set_title(f"Залежність оцінки від рівня погіршення — {ticker}, {criterion}")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"task5_degradation_curve_{ticker.replace('.', '_')}_{criterion}.png", dpi=150)
    plt.close()

    critical_level = None
    for _, row in result.sort_values("Level").iterrows():
        if row[f"{criterion.capitalize()}_Score"] < 0.5 or row["Overall_Score"] < 0.5:
            critical_level = row["Level"]
            break

    if critical_level is None:
        print(f"\n  Критичний рівень (>0.5 на тестованих): не досягнуто в {levels}")
        extrapolated = "потрібен рівень > 0.5" if result[f"{criterion.capitalize()}_Score"].min() >= 0.5 else "N/A"
        print(f"  Оцінка {criterion} залишається ≥0.5 при рівнях {levels}; {extrapolated}")
    else:
        print(f"\n  Критичний рівень погіршення: {critical_level} (оцінка < 0.5)")

    return result


def task6_ticker_sensitivity(
    data: dict[str, pd.DataFrame],
    criterion: str,
    level: float = 0.3,
) -> pd.DataFrame:
    """Завдання 6: чутливість різних тікерів до однакового погіршення."""
    print("\n" + "=" * 60)
    print(f"ЗАВДАННЯ 6: Чутливість тікерів ({criterion}, рівень={level})")
    print("=" * 60)

    degrader = DataDegrader(seed=123)
    rows = []

    for ticker in data:
        baseline = DataQualityAssessor({ticker: data[ticker]}).comprehensive_report()
        degraded_df = degrader.degrade(data[ticker], criterion, level)
        degraded = DataQualityAssessor({ticker: degraded_df}).comprehensive_report()

        rows.append(
            {
                "Ticker": ticker,
                "Baseline_Overall": baseline.loc[ticker, "Overall"],
                "Degraded_Overall": degraded.loc[ticker, "Overall"],
                "Delta_Overall": degraded.loc[ticker, "Overall"] - baseline.loc[ticker, "Overall"],
                "Baseline_Criterion": baseline.loc[ticker, criterion.capitalize()],
                "Degraded_Criterion": degraded.loc[ticker, criterion.capitalize()],
                "Delta_Criterion": (
                    degraded.loc[ticker, criterion.capitalize()] - baseline.loc[ticker, criterion.capitalize()]
                ),
            }
        )
        print(
            f"  {ticker}: {criterion} {rows[-1]['Baseline_Criterion']:.3f} → "
            f"{rows[-1]['Degraded_Criterion']:.3f}, Overall Δ {rows[-1]['Delta_Overall']:+.3f}"
        )

    result = pd.DataFrame(rows).set_index("Ticker").sort_values("Delta_Overall")
    result.to_csv(OUTPUT_DIR / f"task6_sensitivity_{criterion}.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(result))
    width = 0.35
    axes[0].bar(x - width / 2, result["Baseline_Criterion"], width, label="База")
    axes[0].bar(x + width / 2, result["Degraded_Criterion"], width, label="Після погіршення")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(result.index, rotation=15)
    axes[0].set_title(f"{criterion.capitalize()} — порівняння тікерів")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    colors = ["red" if d < -0.1 else "orange" if d < 0 else "green" for d in result["Delta_Overall"]]
    axes[1].bar(result.index, result["Delta_Overall"], color=colors)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title(f"Зміна Overall при погіршенні {criterion} (рівень {level})")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"task6_sensitivity_{criterion}.png", dpi=150)
    plt.close()
    return result


def generate_report(
    baseline_report: pd.DataFrame,
    task3_df: pd.DataFrame,
    task4_df: pd.DataFrame,
    task5_df: pd.DataFrame,
    task6_df: pd.DataFrame,
) -> None:
    """Завдання 7: текстовий звіт."""
    lines = [
        "# Лабораторна робота №3 — Оцінка якості даних",
        "",
        f"**Варіант 3** | Тікери: {', '.join(TICKERS)}",
        f"**Дата виконання:** {datetime.now().strftime('%Y-%m-%d')}",
        "",
        "## 2. Реалізація штучного погіршення",
        "",
        "Клас `DataDegrader` (`data_degrader.py`) підтримує:",
        "- `degrade(df, criterion, level)` — погіршення за одним критерієм;",
        "- `degrade_composite(df, level)` — випадковий вибір 2–4 критеріїв.",
        "",
        "## 1. Оцінка первинних даних",
        "",
        baseline_report.round(3).to_markdown(),
        "",
        "### Висновки",
        "",
    ]

    for ticker, row in baseline_report.iterrows():
        lines.append(f"- **{ticker}**: Overall={row['Overall']:.1%}, рекомендація — {row['Recommendation']}")

    lines.extend(
        [
            "",
            f"## 3. Погіршення за кожним критерієм ({STUDY_TICKER}, рівень 0.3)",
            "",
            task3_df[["Overall", "Delta_Overall"]].round(3).to_markdown(),
            "",
            "Найбільший вплив на загальну оцінку мають критерії з найменшим значенням Overall після погіршення.",
            "",
            f"## 4. Комплексне погіршення ({STUDY_TICKER})",
            "",
            task4_df[["Baseline", "Degraded", "Delta"]].round(3).to_markdown(),
            "",
            f"## 5. Залежність рівня погіршення ({STUDY_TICKER}, {STUDY_CRITERION})",
            "",
            task5_df.round(3).to_markdown(),
            "",
            f"Дослідження показує, як зростання рівня погіршення ({DEGRADATION_LEVELS}) знижує оцінку "
            f"за критерієм {STUDY_CRITERION} та загальний бал.",
            "",
            f"## 6. Чутливість тікерів ({STUDY_CRITERION}, рівень 0.3)",
            "",
            task6_df.round(3).to_markdown(),
            "",
            "Тікери з меншою ліквідністю (ACF.AX, TUA.AX) зазвичай чутливіші до погіршення accuracy, "
            "ніж MSFT.",
            "",
            "## 7. Загальні висновки",
            "",
            "1. Клас `DataQualityAssessor` дозволяє формалізовано оцінити придатність даних для аналітики.",
            "2. Штучне погіршення підтверджує, що різні критерії мають різну «вагу» впливу на загальну оцінку.",
            "3. Комплексне погіршення знижує Overall сильніше, ніж ізольоване за одним критерієм.",
            "4. Для ML/backtesting слід відсіювати тікери з Overall < 0.7 або окремими критеріями < 0.5.",
            "",
            "## Згенеровані файли",
            "",
            "- `task1_baseline_report.csv`, `task1_quality_matrix.png`",
            "- `task3_per_criterion_MSFT.csv`",
            "- `task4_composite_MSFT.csv`, `task4_composite_MSFT.png`",
            "- `task5_levels_MSFT_accuracy.csv`, `task5_degradation_curve_MSFT_accuracy.png`",
            "- `task6_sensitivity_accuracy.csv`, `task6_sensitivity_accuracy.png`",
        ]
    )

    report_path = OUTPUT_DIR / "ЗВІТ_ЛР3_варіант3.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[OK] Звіт збережено: {report_path}")


def main() -> None:
    print("Лабораторна робота №3 | Варіант 3")
    print(f"Тікери: {', '.join(TICKERS)}\n")

    data = download_data(TICKERS, START_DATE, END_DATE)
    if not data:
        print("Не вдалося завантажити дані.")
        return

    baseline_report = task1_baseline_quality(data)
    task2_degradation_api_demo(data, STUDY_TICKER)
    task3_df = task3_per_criterion_degradation(data, STUDY_TICKER, level=0.3)
    task4_df = task4_composite_degradation(data, STUDY_TICKER, level=0.3)
    task5_df = task5_degradation_levels(data, STUDY_TICKER, STUDY_CRITERION, DEGRADATION_LEVELS)
    task6_df = task6_ticker_sensitivity(data, STUDY_CRITERION, level=0.3)
    generate_report(baseline_report, task3_df, task4_df, task5_df, task6_df)

    print("\n[OK] Лабораторна робота №3 виконана.")


if __name__ == "__main__":
    main()
