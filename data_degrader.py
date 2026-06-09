"""
Штучне погіршення якості даних за критеріями (лабораторна робота №3).
"""

import random
from copy import deepcopy

import numpy as np
import pandas as pd

from data_quality_assessor import get_series

CRITERIA = [
    "completeness",
    "accuracy",
    "consistency",
    "timeliness",
    "validity",
    "uniqueness",
]


def _to_standard_df(df: pd.DataFrame) -> pd.DataFrame:
    """Приводить DataFrame до стандартного вигляду з колонками OHLCV."""
    result = pd.DataFrame(index=df.index)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            result[col] = get_series(df, col)
        else:
            result[col] = np.nan
    return result


def _count_to_affect(n: int, level: float, scale: float = 1.0) -> int:
    """Кількість записів для погіршення залежно від рівня (0..1)."""
    return max(1, int(n * level * scale))


class DataDegrader:
    """Штучне погіршення якості фінансових даних."""

    def __init__(self, seed: int | None = 42):
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def degrade(
        self,
        df: pd.DataFrame,
        criterion: str,
        level: float,
    ) -> pd.DataFrame:
        if criterion not in CRITERIA:
            raise ValueError(f"Невідомий критерій: {criterion}. Доступні: {CRITERIA}")

        level = max(0.0, min(1.0, level))
        if level == 0:
            return _to_standard_df(df)

        method = getattr(self, f"_degrade_{criterion}")
        return method(_to_standard_df(df), level)

    def degrade_composite(
        self,
        df: pd.DataFrame,
        level: float,
        criteria: list[str] | None = None,
        n_random: int | None = None,
        seed: int | None = None,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Комплексне погіршення: кілька критеріїв послідовно.
        Якщо criteria=None — випадковий вибір 2-4 критеріїв.
        """
        if seed is not None:
            rng = random.Random(seed)
        else:
            rng = self.rng

        if criteria is None:
            count = n_random or rng.randint(2, min(4, len(CRITERIA)))
            criteria = rng.sample(CRITERIA, count)

        degraded = _to_standard_df(df)
        for criterion in criteria:
            degraded = self.degrade(degraded, criterion, level)
        return degraded, criteria

    def _degrade_completeness(self, df: pd.DataFrame, level: float) -> pd.DataFrame:
        result = df.copy()
        n = len(result)

        drop_count = _count_to_affect(n, level, scale=0.4)
        drop_idx = self.rng.sample(list(result.index), min(drop_count, n - 10))
        result = result.drop(index=drop_idx)

        zero_count = _count_to_affect(len(result), level, scale=0.3)
        zero_idx = self.rng.sample(list(result.index), min(zero_count, len(result)))
        result.loc[zero_idx, "Volume"] = 0
        return result.sort_index()

    def _degrade_accuracy(self, df: pd.DataFrame, level: float) -> pd.DataFrame:
        result = df.copy()
        n = len(result)

        logic_count = _count_to_affect(n, level, scale=0.08)
        logic_idx = self.rng.sample(list(result.index), min(logic_count, n))
        for idx in logic_idx:
            result.loc[idx, "High"] = result.loc[idx, "Low"] * 0.9

        neg_count = max(1, int(n * level * 0.02)) if level >= 0.1 else 0
        if neg_count:
            neg_idx = self.rng.sample(list(result.index), min(neg_count, n))
            result.loc[neg_idx, "Close"] = -abs(result.loc[neg_idx, "Close"])

        spike_count = _count_to_affect(n, level, scale=0.06)
        spike_idx = self.rng.sample(list(result.index), min(spike_count, n))
        for idx in spike_idx:
            pos = result.index.get_loc(idx)
            if pos > 0:
                prev_idx = result.index[pos - 1]
                direction = self.rng.choice([-1, 1])
                result.loc[idx, "Close"] = result.loc[prev_idx, "Close"] * (1 + direction * 0.25)
                result.loc[idx, "High"] = max(result.loc[idx, "High"], result.loc[idx, "Close"])
                result.loc[idx, "Low"] = min(result.loc[idx, "Low"], result.loc[idx, "Close"])

        outlier_count = _count_to_affect(n, level, scale=0.04)
        outlier_idx = self.rng.sample(list(result.index), min(outlier_count, n))
        mean_price = result["Close"].mean()
        for idx in outlier_idx:
            result.loc[idx, "Close"] = mean_price * self.rng.uniform(3, 6)
            result.loc[idx, "High"] = result.loc[idx, "Close"] * 1.01
            result.loc[idx, "Low"] = result.loc[idx, "Close"] * 0.99

        return result

    def _degrade_consistency(self, df: pd.DataFrame, level: float) -> pd.DataFrame:
        result = df.copy()
        n = len(result)

        gap_blocks = max(1, int(level * 5))
        for _ in range(gap_blocks):
            if len(result) < 30:
                break
            start_pos = self.rng.randint(10, len(result) - 20)
            gap_size = self.rng.randint(6, 6 + int(level * 15))
            end_pos = min(start_pos + gap_size, len(result) - 1)
            result = result.drop(result.index[start_pos:end_pos])

        irregular_count = _count_to_affect(n, level, scale=0.05)
        if irregular_count and len(result) > 20:
            positions = sorted(self.rng.sample(range(5, len(result) - 5), min(irregular_count, 10)))
            new_index = list(result.index)
            for pos in positions:
                shifted = new_index[pos] + pd.Timedelta(days=self.rng.choice([2, 4, 7]))
                new_index[pos] = shifted
            result.index = pd.DatetimeIndex(new_index)
            result = result[~result.index.duplicated(keep="first")].sort_index()

        return result

    def _degrade_timeliness(self, df: pd.DataFrame, level: float) -> pd.DataFrame:
        result = df.copy()
        days_to_remove = int(level * 120) + int(level * 30)
        if days_to_remove > 0 and len(result) > days_to_remove + 5:
            result = result.iloc[:-days_to_remove]
        return result

    def _degrade_validity(self, df: pd.DataFrame, level: float) -> pd.DataFrame:
        result = df.copy()
        n = len(result)

        neg_vol_count = max(1, int(n * level * 0.03)) if level >= 0.1 else 0
        if neg_vol_count:
            neg_idx = self.rng.sample(list(result.index), min(neg_vol_count, n))
            result.loc[neg_idx, "Volume"] = -self.rng.randint(100, 5000)

        volatile_count = _count_to_affect(n, level, scale=0.1)
        volatile_idx = self.rng.sample(list(result.index), min(volatile_count, n))
        for idx in volatile_idx:
            pos = result.index.get_loc(idx)
            if pos > 0:
                prev_idx = result.index[pos - 1]
                result.loc[idx, "Close"] = result.loc[prev_idx, "Close"] * self.rng.uniform(0.5, 1.8)
                result.loc[idx, "Open"] = result.loc[prev_idx, "Close"]
                result.loc[idx, "High"] = max(result.loc[idx, "Open"], result.loc[idx, "Close"]) * 1.05
                result.loc[idx, "Low"] = min(result.loc[idx, "Open"], result.loc[idx, "Close"]) * 0.95

        flat_count = _count_to_affect(n, level, scale=0.35)
        flat_idx = self.rng.sample(list(result.index), min(flat_count, n))
        result.loc[flat_idx, "Open"] = result.loc[flat_idx, "Close"]

        zero_price_count = max(1, int(n * level * 0.01)) if level >= 0.3 else 0
        if zero_price_count:
            zero_idx = self.rng.sample(list(result.index), min(zero_price_count, n))
            result.loc[zero_idx, "Close"] = 0

        return result

    def _degrade_uniqueness(self, df: pd.DataFrame, level: float) -> pd.DataFrame:
        result = df.copy()
        n = len(result)

        dup_date_count = _count_to_affect(n, level, scale=0.05)
        dup_rows = []
        for _ in range(dup_date_count):
            row = result.iloc[self.rng.randint(0, len(result) - 1)].copy()
            dup_rows.append(row)

        if dup_rows:
            dup_df = pd.DataFrame(dup_rows)
            dup_df.index = [result.index[self.rng.randint(0, len(result) - 1)] for _ in dup_rows]
            result = pd.concat([result, dup_df]).sort_index()

        full_dup_count = max(1, int(level * 3)) if level >= 0.2 else 0
        for _ in range(full_dup_count):
            idx = self.rng.randint(0, len(result) - 1)
            row = result.iloc[idx].copy()
            extra = pd.DataFrame([row], index=[result.index[idx]])
            result = pd.concat([result, extra]).sort_index()

        stagnation_count = _count_to_affect(n, level, scale=0.2)
        positions = sorted(self.rng.sample(range(1, len(result)), min(stagnation_count, len(result) - 1)))
        for pos in positions:
            result.iloc[pos, result.columns.get_loc("Close")] = result.iloc[pos - 1]["Close"]

        return result


def dataframe_to_yfinance_format(df: pd.DataFrame) -> pd.DataFrame:
    """Повертає копію DataFrame у форматі, сумісному з DataQualityAssessor."""
    return deepcopy(df)
