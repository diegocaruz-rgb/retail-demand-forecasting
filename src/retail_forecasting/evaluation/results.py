"""Estructuras de resultados de backtesting."""

from dataclasses import dataclass

import polars as pl

from retail_forecasting.evaluation.metrics import (
    MetricResult,
    calculate_metrics,
)
from retail_forecasting.forecasting.temporal_split import (
    TemporalWindow,
)


@dataclass(frozen=True, slots=True)
class FoldResult:
    """Resultados de una ventana de validación."""

    window: TemporalWindow
    n_train: int
    metrics: MetricResult
    predictions: pl.DataFrame

    @property
    def fold(self) -> int:
        """Obtener el identificador del fold."""

        return self.window.fold

    @property
    def n_evaluation(self) -> int:
        """Obtener el número de observaciones evaluadas."""

        return self.metrics.n_observations


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Resultados consolidados de un modelo."""

    model_name: str
    folds: tuple[FoldResult, ...]

    def __post_init__(self) -> None:
        """Validar la estructura de resultados."""

        if not self.model_name.strip():
            raise ValueError(
                "El nombre del modelo no puede estar vacío"
            )

        if not self.folds:
            raise ValueError(
                "El backtesting debe contener al menos un fold"
            )

        fold_ids = [result.fold for result in self.folds]

        if len(fold_ids) != len(set(fold_ids)):
            raise ValueError(
                "Existen identificadores de fold duplicados"
            )

    @property
    def n_folds(self) -> int:
        """Obtener el número de folds evaluados."""

        return len(self.folds)

    @property
    def n_predictions(self) -> int:
        """Obtener el total de observaciones evaluadas."""

        return sum(
            result.n_evaluation
            for result in self.folds
        )

    def to_metrics_frame(self) -> pl.DataFrame:
        """Construir una tabla de métricas por fold."""

        return pl.DataFrame(
            [
                {
                    "model": self.model_name,
                    "fold": result.fold,
                    "train_start": result.window.train_start,
                    "train_end": result.window.train_end,
                    "evaluation_start": (
                        result.window.evaluation_start
                    ),
                    "evaluation_end": (
                        result.window.evaluation_end
                    ),
                    "n_train": result.n_train,
                    "n_evaluation": result.n_evaluation,
                    "rmsle": result.metrics.rmsle,
                    "wape": result.metrics.wape,
                    "mae": result.metrics.mae,
                }
                for result in self.folds
            ]
        ).sort("fold")

    def to_predictions_frame(self) -> pl.DataFrame:
        """Consolidar las predicciones de todos los folds."""

        return pl.concat(
            [
                result.predictions.with_columns(
                    pl.lit(self.model_name).alias("model"),
                    pl.lit(result.fold).alias("fold"),
                )
                for result in self.folds
            ],
            how="vertical",
        ).sort(
            ["fold", "store_nbr", "family", "date"]
        )

    def global_metrics(self) -> MetricResult:
        """Calcular métricas sobre todas las predicciones."""

        predictions = self.to_predictions_frame()

        return calculate_metrics(
            predictions["sales"].to_numpy(),
            predictions["prediction"].to_numpy(),
        )

    def summary(self) -> pl.DataFrame:
        """Resumir el rendimiento y estabilidad del modelo."""

        metrics = self.to_metrics_frame()

        global_result = self.global_metrics()

        return metrics.select(
            pl.lit(self.model_name).alias("model"),
            pl.lit(self.n_folds).alias("n_folds"),
            pl.lit(self.n_predictions).alias("n_predictions"),
            pl.col("rmsle").mean().alias("rmsle_mean"),
            pl.col("rmsle").std(ddof=0).alias("rmsle_std"),
            pl.col("wape").mean().alias("wape_mean"),
            pl.col("wape").std(ddof=0).alias("wape_std"),
            pl.col("mae").mean().alias("mae_mean"),
            pl.col("mae").std(ddof=0).alias("mae_std"),
            pl.lit(global_result.rmsle).alias("rmsle_global"),
            pl.lit(global_result.wape).alias("wape_global"),
            pl.lit(global_result.mae).alias("mae_global"),
        )