"""
Клас для оцінки якості даних (лабораторна робота №3).
"""

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def get_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Повертає Series незалежно від формату колонки yfinance."""
    col = df[column]
    if isinstance(col, pd.DataFrame):
        return col.iloc[:, 0]
    return col


class DataQualityAssessor:
    """Клас для оцінки якості даних за 6 критеріями."""

    CRITERIA = [
        "completeness",
        "accuracy",
        "consistency",
        "timeliness",
        "validity",
        "uniqueness",
    ]

    def __init__(self, data_dict: dict[str, pd.DataFrame]):
        self.raw_data = data_dict
        self.processed_data: dict[str, pd.DataFrame] = {}
        self.scores: dict[str, dict] = {}
        self._preprocess_data()

    def _preprocess_data(self) -> None:
        for ticker, df in self.raw_data.items():
            processed = pd.DataFrame(index=df.index)
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                if col in df.columns:
                    processed[col] = get_series(df, col)
                else:
                    processed[col] = np.nan
            self.processed_data[ticker] = processed

    def assess_completeness(self) -> dict:
        results = {}
        for ticker, df in self.processed_data.items():
            all_days = pd.date_range(start=df.index.min(), end=df.index.max(), freq="D")
            trading_days = len(df)
            calendar_days = len(all_days)
            missing_days = calendar_days - trading_days
            missing_pct = (missing_days / calendar_days) * 100 if calendar_days else 0

            if "Volume" in df.columns:
                zero_volume = int((df["Volume"] == 0).sum())
                zero_volume_pct = (zero_volume / trading_days) * 100 if trading_days else 0
            else:
                zero_volume = 0
                zero_volume_pct = 0

            completeness = 1.0 - (missing_pct / 100) - (zero_volume_pct / 100 * 0.5)
            completeness = max(0, min(1, completeness))

            results[ticker] = {
                "score": completeness,
                "details": {
                    "trading_days": trading_days,
                    "calendar_days": calendar_days,
                    "missing_days": missing_days,
                    "missing_pct": missing_pct,
                    "zero_volume": zero_volume,
                    "zero_volume_pct": zero_volume_pct,
                },
            }
        self.scores["completeness"] = results
        return results

    def assess_accuracy(self) -> dict:
        results = {}
        for ticker, df in self.processed_data.items():
            issues = []
            penalty = 0.0
            extreme_returns = 0
            extreme_z = 0

            if (df["High"] < df["Low"]).any():
                issues.append("High < Low")
                penalty += 0.1
            if (df["High"] < df["Close"]).any():
                issues.append("High < Close")
                penalty += 0.1
            if (df["Low"] > df["Close"]).any():
                issues.append("Low > Close")
                penalty += 0.1

            if (df["Close"] <= 0).any():
                issues.append("Негативні ціни")
                penalty += 0.2

            returns = df["Close"].pct_change() * 100
            extreme_returns = int((abs(returns) > 20).sum())
            if extreme_returns > 0:
                extreme_pct = (extreme_returns / len(df)) * 100
                issues.append(f"{extreme_returns} днів зміна >20% ({extreme_pct:.1f}%)")
                penalty += extreme_pct / 100

            std = df["Close"].std()
            if std and std > 0:
                z_scores = np.abs((df["Close"] - df["Close"].mean()) / std)
                extreme_z = int((z_scores > 5).sum())
                if extreme_z > 0:
                    issues.append(f"{extreme_z} викидів за Z-оцінкою >5σ")
                    penalty += extreme_z / len(df) * 2

            accuracy = max(0, 1 - penalty)
            results[ticker] = {
                "score": accuracy,
                "details": {
                    "issues": issues,
                    "penalty": penalty,
                    "extreme_returns": extreme_returns,
                    "extreme_z": extreme_z,
                },
            }
        self.scores["accuracy"] = results
        return results

    def assess_consistency(self) -> dict:
        results = {}
        for ticker, df in self.processed_data.items():
            intervals = df.index.to_series().diff().dt.days.dropna()
            normal_intervals = int(intervals.isin([1, 3]).sum())
            consistency_pct = (normal_intervals / len(intervals)) * 100 if len(intervals) > 0 else 100

            large_gaps = intervals[intervals > 5]
            consistency = consistency_pct / 100
            if len(large_gaps) > 0 and len(intervals) > 0:
                consistency *= 1 - len(large_gaps) / len(intervals)

            results[ticker] = {
                "score": consistency,
                "details": {
                    "min_interval": int(intervals.min()) if len(intervals) > 0 else 0,
                    "max_interval": int(intervals.max()) if len(intervals) > 0 else 0,
                    "avg_interval": float(intervals.mean()) if len(intervals) > 0 else 0,
                    "normal_intervals_pct": consistency_pct,
                    "large_gaps": len(large_gaps),
                    "large_gaps_dates": [
                        d.strftime("%Y-%m-%d") for d in large_gaps.index[:3]
                    ]
                    if len(large_gaps) > 0
                    else [],
                },
            }
        self.scores["consistency"] = results
        return results

    def assess_timeliness(self) -> dict:
        results = {}
        current_date = datetime.now()
        for ticker, df in self.processed_data.items():
            last_date = df.index.max()
            days_delay = (current_date - last_date).days

            if days_delay <= 1:
                timeliness, status = 1.0, "Актуально"
            elif days_delay <= 5:
                timeliness, status = 0.8, "Невелика затримка"
            elif days_delay <= 20:
                timeliness, status = 0.5, "Застарілі дані"
            elif days_delay <= 60:
                timeliness, status = 0.2, "Критично застарілі"
            else:
                timeliness, status = 0.0, "Архівні дані"

            results[ticker] = {
                "score": timeliness,
                "details": {
                    "last_date": last_date.strftime("%Y-%m-%d"),
                    "days_delay": days_delay,
                    "status": status,
                },
            }
        self.scores["timeliness"] = results
        return results

    def assess_validity(self) -> dict:
        results = {}
        for ticker, df in self.processed_data.items():
            violations = []
            penalty = 0.0
            volatility = 0.0
            no_change_pct = 0.0

            if (df["Close"] <= 0).any():
                violations.append("Негативні або нульові ціни")
                penalty += 0.2

            if "Volume" in df.columns and (df["Volume"] < 0).any():
                violations.append("Від'ємний об'єм торгів")
                penalty += 0.1

            returns = df["Close"].pct_change().dropna()
            if len(returns) > 1:
                volatility = float(returns.std() * np.sqrt(252))
                if volatility > 1.0:
                    violations.append(f"Екстремальна волатильність: {volatility:.1%}")
                    penalty += min(0.3, volatility / 5)

            no_change = int((df["Close"] == df["Open"]).sum())
            no_change_pct = no_change / len(df) if len(df) else 0
            if no_change_pct > 0.5:
                violations.append(f"Аномально багато днів без змін: {no_change_pct:.1%}")
                penalty += 0.2

            validity = max(0, 1 - penalty)
            results[ticker] = {
                "score": validity,
                "details": {
                    "violations": violations,
                    "penalty": penalty,
                    "volatility": volatility,
                    "no_change_pct": no_change_pct,
                },
            }
        self.scores["validity"] = results
        return results

    def assess_uniqueness(self) -> dict:
        results = {}
        for ticker, df in self.processed_data.items():
            issues = []
            penalty = 0.0

            duplicate_dates = int(df.index.duplicated().sum())
            if duplicate_dates > 0:
                issues.append(f"{duplicate_dates} дублікатів дат")
                penalty += duplicate_dates / len(df)

            duplicate_rows = int(df.duplicated().sum())
            if duplicate_rows > 0:
                issues.append(f"{duplicate_rows} повних дублікатів рядків")
                penalty += duplicate_rows / len(df) * 2

            price_duplicates = int((df["Close"] == df["Close"].shift(1)).sum())
            price_dup_pct = price_duplicates / len(df) if len(df) else 0
            if price_dup_pct > 0.1:
                issues.append(f"Аномально багато повторів цін: {price_dup_pct:.1%}")
                penalty += price_dup_pct

            uniqueness = max(0, 1 - min(penalty, 1))
            results[ticker] = {
                "score": uniqueness,
                "details": {
                    "issues": issues,
                    "penalty": penalty,
                    "duplicate_dates": duplicate_dates,
                    "duplicate_rows": duplicate_rows,
                    "price_duplicates_pct": price_dup_pct,
                },
            }
        self.scores["uniqueness"] = results
        return results

    def comprehensive_report(self) -> pd.DataFrame:
        self.assess_completeness()
        self.assess_accuracy()
        self.assess_consistency()
        self.assess_timeliness()
        self.assess_validity()
        self.assess_uniqueness()

        report_data = []
        for ticker in self.processed_data:
            row = {"Ticker": ticker}
            for criterion in self.CRITERIA:
                row[criterion.capitalize()] = self.scores[criterion][ticker]["score"]

            scores = [row[c.capitalize()] for c in self.CRITERIA]
            row["Overall"] = float(np.mean(scores))

            if row["Overall"] < 0.5:
                row["Recommendation"] = "НЕ ПРИДАТНІ"
            elif row["Overall"] < 0.7:
                row["Recommendation"] = "Обмежене використання"
            elif row["Overall"] < 0.9:
                row["Recommendation"] = "Придатні"
            else:
                row["Recommendation"] = "ВІДМІННА якість"

            report_data.append(row)

        report_df = pd.DataFrame(report_data).set_index("Ticker")
        return report_df

    def get_criterion_score(self, ticker: str, criterion: str) -> float:
        if criterion not in self.scores:
            getattr(self, f"assess_{criterion}")()
        return self.scores[criterion][ticker]["score"]

    def detailed_report(self, ticker: str) -> str:
        if ticker not in self.processed_data:
            return f"Тікер {ticker} не знайдено"

        if not self.scores:
            self.comprehensive_report()

        lines = [
            "",
            "=" * 60,
            f"ДЕТАЛЬНИЙ ЗВІТ ПРО ЯКІСТЬ ДАНИХ: {ticker}",
            "=" * 60,
        ]
        for criterion in self.CRITERIA:
            data = self.scores[criterion][ticker]
            lines.append(f"\n>> {criterion.upper()}: {data['score']:.1%}")
            for key, value in data.get("details", {}).items():
                if isinstance(value, list):
                    if value:
                        lines.append(f"  • {key}: {value}")
                elif isinstance(value, float):
                    lines.append(f"  • {key}: {value:.2f}")
                else:
                    lines.append(f"  • {key}: {value}")

        report_text = "\n".join(lines)
        print(report_text)
        return report_text

    def visualize_quality(self, save_path: str = "quality_matrix.png") -> pd.DataFrame:
        report = self.comprehensive_report()
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        criteria = [c.capitalize() for c in self.CRITERIA]
        sns.heatmap(
            report[criteria].T,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
            cbar_kws={"label": "Оцінка якості"},
            ax=axes[0],
        )
        axes[0].set_title("Матриця якості даних за критеріями")
        axes[0].set_xlabel("Тікер")
        axes[0].set_ylabel("Критерій")

        bars = axes[1].bar(report.index, report["Overall"])
        axes[1].axhline(y=0.7, color="red", linestyle="--", label="Поріг придатності (0.7)")
        axes[1].axhline(y=0.5, color="orange", linestyle="--", label="Критичний поріг (0.5)")
        axes[1].set_title("Загальна оцінка якості даних")
        axes[1].set_xlabel("Тікер")
        axes[1].set_ylabel("Загальна оцінка (0-1)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        for bar, score in zip(bars, report["Overall"]):
            if score >= 0.9:
                bar.set_color("darkgreen")
            elif score >= 0.7:
                bar.set_color("lightgreen")
            elif score >= 0.5:
                bar.set_color("orange")
            else:
                bar.set_color("red")

        plt.suptitle("Професійна оцінка якості фінансових даних", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        return report
