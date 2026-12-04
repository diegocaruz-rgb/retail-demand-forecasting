"""Adaptadores para modelos de forecasting."""

from dataclasses import dataclass
from datetime import date, timedelta

import polars as pl

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    SEASONAL_PERIOD,
    SERIES_COLUMNS,
    TARGET_COLUMN,
)
from retail_forecasting.forecasting.seasonal_naive import (
    seasonal_naive_forecast,
)


@dataclass(frozen=True, slots=True)
class SeasonalNaiveAdapter:
    """Adaptar Seasonal Naive al contrato ForecastModel."""

    seasonal_period: int = SEASONAL_PERIOD

    def __post_init__(self) -> None:
        """Validar la configuración del adaptador."""

        if self.seasonal_period <= 0:
            raise ValueError(
                "El periodo estacional debe ser positivo"
            )

    def __call__(
        self,
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> pl.DataFrame:
        """Generar pronósticos para las fechas solicitadas."""

        keys = [DATE_COLUMN, *SERIES_COLUMNS]

        missing_columns = set(keys) - set(future.columns)

        if missing_columns:
            raise ValueError(
                f"Columnas faltantes: {sorted(missing_columns)}"
            )

        if future.is_empty():
            raise ValueError(
                "El conjunto futuro está vacío"
            )

        if TARGET_COLUMN in future.columns:
            raise ValueError(
                "El conjunto futuro no debe contener el target"
            )

        if future.schema[DATE_COLUMN] != pl.Date:
            raise ValueError(
                "La columna de fecha debe ser de tipo Date"
            )

        if future.select(keys).null_count().sum_horizontal().item():
            raise ValueError(
                "El conjunto futuro contiene claves nulas"
            )

        if future.select(keys).is_duplicated().any():
            raise ValueError(
                "El conjunto futuro contiene claves duplicadas"
            )

        future_dates = (
            future[DATE_COLUMN]
            .unique()
            .sort()
            .to_list()
        )

        horizon = len(future_dates)

        expected_dates = [
            forecast_origin + timedelta(days=day)
            for day in range(1, horizon + 1)
        ]

        if future_dates != expected_dates:
            raise ValueError(
                "Las fechas futuras deben ser consecutivas "
                "y posteriores al origen"
            )

        return seasonal_naive_forecast(
            train=train,
            forecast_origin=forecast_origin,
            horizon=horizon,
            seasonal_period=self.seasonal_period,
        )