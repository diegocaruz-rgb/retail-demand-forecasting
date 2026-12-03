"""Generación de ventanas temporales para forecasting."""

from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True, slots=True)
class TemporalWindow:
    """Representar una ventana de evaluación temporal."""

    fold: int
    train_start: date
    train_end: date
    evaluation_start: date
    evaluation_end: date

    @property
    def evaluation_days(self) -> int:
        """Calcular la duración del periodo de evaluación."""

        return (
            self.evaluation_end - self.evaluation_start
        ).days + 1

    @property
    def training_days(self) -> int:
        """Calcular la duración del periodo de entrenamiento."""

        return (
            self.train_end - self.train_start
        ).days + 1


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    """Agrupar las ventanas de validación y prueba final."""

    validation_windows: tuple[TemporalWindow, ...]
    test_window: TemporalWindow


def generate_temporal_splits(
    history_start: date,
    history_end: date,
    forecast_horizon: int,
    n_folds: int,
    step: int,
    test_horizon: int,
) -> TemporalSplit:
    """Generar ventanas de backtesting con entrenamiento expansivo."""

    if history_start >= history_end:
        raise ValueError("Rango histórico inválido")

    if forecast_horizon <= 0:
        raise ValueError("El horizonte debe ser positivo")

    if n_folds <= 0:
        raise ValueError("El número de folds debe ser positivo")

    if step < forecast_horizon:
        raise ValueError(
            "El desplazamiento no puede ser menor al horizonte"
        )

    if test_horizon <= 0:
        raise ValueError("El horizonte de prueba debe ser positivo")

    if test_horizon != forecast_horizon:
        raise ValueError(
            "El horizonte de prueba debe coincidir con el de forecasting"
        )

    test_start = history_end - timedelta(
        days=test_horizon - 1
    )

    test_window = TemporalWindow(
        fold=n_folds + 1,
        train_start=history_start,
        train_end=test_start - timedelta(days=1),
        evaluation_start=test_start,
        evaluation_end=history_end,
    )

    validation_windows: list[TemporalWindow] = []

    for index in range(n_folds):

        remaining_folds = n_folds - index - 1

        evaluation_end = (
            test_start
            - timedelta(days=1)
            - timedelta(days=remaining_folds * step)
        )

        evaluation_start = evaluation_end - timedelta(
            days=forecast_horizon - 1
        )

        train_end = evaluation_start - timedelta(days=1)

        if train_end < history_start:
            raise ValueError(
                "Histórico insuficiente para generar las ventanas"
            )

        window = TemporalWindow(
            fold=index + 1,
            train_start=history_start,
            train_end=train_end,
            evaluation_start=evaluation_start,
            evaluation_end=evaluation_end,
        )

        validation_windows.append(window)

    return TemporalSplit(
        validation_windows=tuple(validation_windows),
        test_window=test_window,
    )