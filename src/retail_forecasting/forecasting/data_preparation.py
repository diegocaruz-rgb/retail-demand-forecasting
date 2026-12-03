"""Preparación de datos para el modelado de forecasting."""

import polars as pl

from retail_forecasting.config.settings import (
    DATE_COLUMN,
    MODEL_FEATURES,
    SERIES_COLUMNS,
    TARGET_COLUMN,
)
from retail_forecasting.forecasting.data_validation import (
    validate_modeling_schema,
)


def prepare_modeling_data(
    lf: pl.LazyFrame,
) -> pl.LazyFrame:
    """Preparar observaciones históricas para entrenamiento."""

    validate_modeling_schema(lf)

    selected_columns = (
        DATE_COLUMN,
        *MODEL_FEATURES,
        TARGET_COLUMN,
    )

    return (
        lf
        .filter(~pl.col("is_missing_date"))
        .select(selected_columns)
        .sort([*SERIES_COLUMNS, DATE_COLUMN])
    )