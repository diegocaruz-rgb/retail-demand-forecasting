"""Métricas de evaluación para modelos de forecasting."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class MetricResult:
    """Almacenar los resultados de evaluación."""

    rmsle: float
    wape: float
    mae: float
    n_observations: int


def _validate_metric_inputs(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Convertir y validar las entradas de las métricas."""

    actual = np.asarray(
        y_true,
        dtype=np.float64,
    )

    predicted = np.asarray(
        y_pred,
        dtype=np.float64,
    )

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError(
            "Las entradas deben ser unidimensionales"
        )

    if actual.size == 0 or predicted.size == 0:
        raise ValueError(
            "Las entradas no pueden estar vacías"
        )

    if actual.shape != predicted.shape:
        raise ValueError(
            "Las entradas deben tener la misma longitud"
        )

    if not np.isfinite(actual).all():
        raise ValueError(
            "Las ventas reales contienen valores no finitos"
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Los pronósticos contienen valores no finitos"
        )

    if np.any(actual < 0):
        raise ValueError(
            "Las ventas reales no pueden ser negativas"
        )

    if np.any(predicted < 0):
        raise ValueError(
            "Los pronósticos no pueden ser negativos"
        )

    return actual, predicted


def _calculate_rmsle(
    actual: NDArray[np.float64],
    predicted: NDArray[np.float64],
) -> float:
    """Calcular RMSLE sobre entradas previamente validadas."""

    log_errors = (
        np.log1p(predicted)
        - np.log1p(actual)
    )

    return float(
        np.sqrt(np.mean(np.square(log_errors)))
    )


def _calculate_wape(
    actual: NDArray[np.float64],
    predicted: NDArray[np.float64],
) -> float:
    """Calcular WAPE sobre entradas previamente validadas."""

    denominator = np.sum(np.abs(actual))

    if denominator == 0:
        raise ValueError(
            "WAPE indefinido: la suma de ventas reales es cero"
        )

    numerator = np.sum(
        np.abs(actual - predicted)
    )

    return float(
        numerator / denominator * 100
    )


def _calculate_mae(
    actual: NDArray[np.float64],
    predicted: NDArray[np.float64],
) -> float:
    """Calcular MAE sobre entradas previamente validadas."""

    return float(
        np.mean(np.abs(actual - predicted))
    )


def rmsle(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> float:
    """Calcular el error cuadrático medio logarítmico."""

    actual, predicted = _validate_metric_inputs(
        y_true,
        y_pred,
    )

    return _calculate_rmsle(actual, predicted)


def wape(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> float:
    """Calcular el error absoluto ponderado porcentual."""

    actual, predicted = _validate_metric_inputs(
        y_true,
        y_pred,
    )

    return _calculate_wape(actual, predicted)


def mae(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> float:
    """Calcular el error absoluto medio."""

    actual, predicted = _validate_metric_inputs(
        y_true,
        y_pred,
    )

    return _calculate_mae(actual, predicted)


def calculate_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> MetricResult:
    """Calcular conjuntamente las métricas de forecasting."""

    actual, predicted = _validate_metric_inputs(
        y_true,
        y_pred,
    )

    return MetricResult(
        rmsle=_calculate_rmsle(actual, predicted),
        wape=_calculate_wape(actual, predicted),
        mae=_calculate_mae(actual, predicted),
        n_observations=int(actual.size),
    )