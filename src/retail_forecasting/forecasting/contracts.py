"""Contratos para modelos de forecasting."""

from datetime import date
from typing import Protocol

import polars as pl


class ForecastModel(Protocol):
    """Contrato común para modelos de forecasting."""

    def __call__(
        self,
        train: pl.DataFrame,
        future: pl.DataFrame,
        forecast_origin: date,
    ) -> pl.DataFrame:
        """Generar pronósticos para las fechas futuras."""
        ...